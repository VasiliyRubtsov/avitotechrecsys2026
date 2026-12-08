"""Stage 2, candidate family "hubness" (hub): item-side normalisation of the embedding similarities.  The model sees how similar a candidate is
to the user / to the user's history, normalised inside the feed (z, rank).  Here the same similarities are normalised along the other
axis: against the item's EARLIER audience.  Pool for a row = earlier feeds (strictly smaller timestamp, all splits) of OTHER users where
the same item was a candidate (as in aud2.py).  For each similarity x in
  cu = cos(candidate, user_emb), mx = max cos(candidate, history events), mn = mean cos(candidate, history), m8 = max cos over the 8 newest events
columns hub_<x>_mean (mean of x over the pool) and hub_<x>_dev (x of this row minus that mean); for cu and mx also hub_<x>_z = dev / sd over
the pool (pool >= 3).  No labels, no future, no feeds of the same user.
Output: prep/<split>/extra_hub.npy, prep/<split>/extra_aud2hub.npy (aud2 + hub), raw float32 in s2feat/<split>/hub_*.npy."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import sys, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/root/kit"); import kit
SP = ["train", "val", "test"]; t0 = time.time(); P = lambda *a: print(*a, "|", round(time.time() - t0), "s", flush=True)
FE = {s: kit.read_feeds(s) for s in SP}; M = {s: FE[s]["M"].astype(np.int64) for s in SP}; H = {s: FE[s]["H"].astype(np.int64) for s in SP}
CO = {s: np.r_[0, np.cumsum(M[s])] for s in SP}; HO = {s: np.r_[0, np.cumsum(H[s])] for s in SP}
N = {s: int(M[s].sum()) for s in SP}; off = np.cumsum([0] + [N[s] for s in SP]); tot = int(off[-1]); SIM = ["cu", "mx", "mn", "m8"]
RAW = "/root/work/s2feat/_hub_raw"; os.makedirs(RAW, exist_ok=True)

def unit(x):
    x = x.astype(np.float32); return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)

def work(arg):
    s, a, b = arg; tab = kit.item_table(s); c0, c1 = CO[s][a], CO[s][b]; h0, h1 = HO[s][a], HO[s][b]
    ei = np.asarray(kit.flat(s, "cand_emb_idx", mmap=True)[c0:c1]).astype(np.int64); hi = np.asarray(kit.flat(s, "hist_emb_idx", mmap=True)[h0:h1]).astype(np.int64)
    C = unit(tab[np.maximum(ei, 0)]); Hm = unit(tab[np.maximum(hi, 0)]); U = unit(np.asarray(kit.flat(s, "user_emb", mmap=True)[a:b]))
    out = np.full((4, c1 - c0), np.nan, np.float32)
    for k in range(a, b):
        ca, cb = CO[s][k] - c0, CO[s][k + 1] - c0; ha, hb = HO[s][k] - h0, HO[s][k + 1] - h0; c = C[ca:cb]; okc = ei[ca:cb] >= 0
        out[0, ca:cb] = np.where(okc, c @ U[k - a], np.nan); hh = Hm[ha:hb][hi[ha:hb] >= 0]
        if len(hh):
            S = c @ hh.T; out[1, ca:cb] = np.where(okc, S.max(1), np.nan); out[2, ca:cb] = np.where(okc, S.mean(1), np.nan); out[3, ca:cb] = np.where(okc, S[:, :8].max(1), np.nan)
    return s, c0, out

if not os.path.exists(f"{RAW}/done"):
    mm = {s: np.lib.format.open_memmap(f"{RAW}/{s}.npy", mode="w+", dtype=np.float32, shape=(4, N[s])) for s in SP}
    tasks = [(s, a, min(a + 1000, len(M[s]))) for s in SP for a in range(0, len(M[s]), 1000)]
    with Pool(int(os.environ.get("NP", 56))) as pool:
        for j, (s, c0, o) in enumerate(pool.imap_unordered(work, tasks, chunksize=4)):
            mm[s][:, c0:c0 + o.shape[1]] = o
            if j % 400 == 0: P("chunks", j, "of", len(tasks))
    for s in SP: mm[s].flush()
    del mm; open(f"{RAW}/done", "w").write("1"); P("similarities done")
X = {nm: np.concatenate([np.load(f"{RAW}/{s}.npy", mmap_mode="r")[j] for s in SP]).astype(np.float64) for j, nm in enumerate(SIM)}
for nm in SIM: print(nm, "nan share", float(np.isnan(X[nm]).mean()), "mean", float(np.nanmean(X[nm][:5_000_000])), flush=True)
# ---- pool machinery (the same as aud2.py)
rep = lambda key: np.concatenate([np.repeat(np.asarray(FE[s][key]), M[s]) for s in SP])
item = np.concatenate([np.asarray(kit.flat(s, "cand_item_id", mmap=True)) for s in SP]); _, inv = np.unique(item, return_inverse=True); del item; inv = inv.astype(np.int64)
ts = rep("timestamp").astype(np.int64); uid = rep("user_id").astype(np.int64)
oa = np.lexsort((ts, inv)); ia = inv[oa]; ta = ts[oa]
new_item = np.r_[True, ia[1:] != ia[:-1]]; new_blk = new_item | np.r_[True, ta[1:] != ta[:-1]]
idx = np.arange(tot); blk_start = np.maximum.accumulate(np.where(new_blk, idx, 0)); item_start = np.maximum.accumulate(np.where(new_item, idx, 0)); del ia, ta, new_blk, new_item
ob = np.lexsort((ts, uid, inv)); ib = inv[ob]; ub = uid[ob]
new_grp = np.r_[True, (ib[1:] != ib[:-1]) | (ub[1:] != ub[:-1])]; grp_start = np.maximum.accumulate(np.where(new_grp, idx, 0)); ident_b = ub != 0; del ib, ub, new_grp, ts, uid, inv
P("sorted")
def before(v):      # sum of v over earlier feeds of other users with the same item, per row (original order)
    ca = np.concatenate([[0.0], np.cumsum(v[oa])]); out = np.empty(tot); out[oa] = ca[blk_start] - ca[item_start]; del ca
    cb = np.concatenate([[0.0], np.cumsum(v[ob])]); own = np.where(ident_b, cb[idx] - cb[grp_start], 0.0); o2 = np.empty(tot); o2[ob] = own
    return out - o2
cols = {}
for nm in SIM:
    x = X.pop(nm); ok = ~np.isnan(x); x0 = np.where(ok, x, 0.0); sw = before(ok.astype(np.float64)); has = sw > 0.5; sw1 = np.maximum(sw, 1)
    m = np.where(has, before(x0) / sw1, np.nan); cols[f"hub_{nm}_mean"] = m.astype(np.float32); dev = np.where(ok, x - m, np.nan); cols[f"hub_{nm}_dev"] = dev.astype(np.float32)
    if nm in ("cu", "mx"):
        sd = np.sqrt(np.maximum(before(x0 * x0) / sw1 - np.nan_to_num(m) ** 2, 0)); cols[f"hub_{nm}_z"] = np.where(sw > 2.5, dev / np.maximum(sd, 0.02), np.nan).astype(np.float32)
    P(nm, "rows with a pool", float(has.mean()))
del oa, ob, blk_start, item_start, grp_start, ident_b, idx
names = list(cols); P("columns", names)
Mt = M["train"]; a0 = int(Mt[:-100000].sum()); y = np.asarray(kit.flat("train", "cand_target", mmap=True)[a0:N["train"]]); sz = Mt[-100000:]
raw = np.load(f"{RAW}/train.npy", mmap_mode="r")
for j, nm in enumerate(SIM):
    x = np.asarray(raw[j, a0:N["train"]]).astype(np.float64); print("ndcg by raw", nm, round(float(np.mean(kit.ndcg_per_feed(np.nan_to_num(x, nan=np.nanmean(x)), y, sz))), 5), flush=True)
for nm in names:
    x = cols[nm][a0:N["train"]].astype(np.float64); x = np.nan_to_num(x, nan=np.nanmean(x))
    print("ndcg by", nm, round(float(np.mean(kit.ndcg_per_feed(x, y, sz))), 5), "by minus", round(float(np.mean(kit.ndcg_per_feed(-x, y, sz))), 5), flush=True)
for s in SP: os.makedirs(f"/root/work/s2feat/{s}", exist_ok=True)
tr = slice(0, off[1]); Z = {s: np.zeros((N[s], len(names)), np.float16) for s in SP}
for j, nm in enumerate(names):
    x = cols[nm].astype(np.float64); mu = np.nanmean(x[tr]); sd = np.nanstd(x[tr]) + 1e-6; line = [nm, f"mean {mu:.4f} std {sd:.4f}"]
    for i, s in enumerate(SP):
        np.save(f"/root/work/s2feat/{s}/{nm}.npy", cols[nm][off[i]:off[i + 1]]); z = (x[off[i]:off[i + 1]] - mu) / sd
        line.append(f"{s}: z mean {np.nanmean(z):+.2f} std {np.nanstd(z):.2f} nan {np.isnan(z).mean():.3f}"); Z[s][:, j] = np.clip(np.nan_to_num(z, nan=0.0), -8, 8).astype(np.float16)
    print(" | ".join(line), flush=True)
for s in SP:
    np.save(f"/root/work/prep/{s}/extra_hub.npy", Z[s]); a2 = np.load(f"/root/work/prep/{s}/extra_aud2.npy", mmap_mode="r")
    np.save(f"/root/work/prep/{s}/extra_aud2hub.npy", np.concatenate([np.asarray(a2), Z[s]], 1))
json.dump(names, open("/root/work/prep/extra_hub.json", "w")); P("HUB_DONE")
