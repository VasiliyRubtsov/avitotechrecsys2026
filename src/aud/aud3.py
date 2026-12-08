"""Stage 2, second block of the causal "audience" family.  Pool for a row = EARLIER feeds (strictly smaller timestamp, all splits) of
OTHER users where the same item was a candidate (as in aud2.py).  New columns:
  aud3_ucos   cos(user_emb of this user, mean user_emb of the item's earlier audience)
  aud3_uconc  norm of the mean audience user_emb / mean norm of its members (how focused the audience is)
  aud3_r1_mean, aud3_r1_dev   mean in-feed percentile of the item's f1 in earlier feeds; this feed's percentile minus that mean
  aud3_r5_mean, aud3_r5_dev   same for f5
No labels, no future, no feeds of the same user.  Output: prep/<split>/extra_aud3.npy (standardised float16), prep/<split>/extra_aud23.npy
(aud2 + aud3), raw float32 columns in s2feat/<split>/aud3_*.npy."""
import sys, os, json, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/root/kit"); import kit
SP = ["train", "val", "test"]; t0 = time.time()
fe = {s: kit.read_feeds(s) for s in SP}; M = {s: fe[s]["M"].astype(np.int64) for s in SP}; N = {s: int(M[s].sum()) for s in SP}
off = np.cumsum([0] + [N[s] for s in SP]); tot = int(off[-1]); nf = [len(M[s]) for s in SP]; foff = np.cumsum([0] + nf)
rep = lambda key, f=lambda a: a: np.concatenate([np.repeat(f(np.asarray(fe[s][key])), M[s]) for s in SP])
item = np.concatenate([np.asarray(kit.flat(s, "cand_item_id", mmap=True)) for s in SP]); _, inv = np.unique(item, return_inverse=True); del item; inv = inv.astype(np.int64)
ts = rep("timestamp").astype(np.int64); uid = rep("user_id").astype(np.int64)
fidx = np.concatenate([np.repeat(np.arange(nf[i]) + foff[i], M[s]) for i, s in enumerate(SP)])      # global feed index per row
Mrow = np.concatenate([np.repeat(M[s], M[s]) for s in SP])
oa = np.lexsort((ts, inv)); ia = inv[oa]; ta = ts[oa]
new_item = np.r_[True, ia[1:] != ia[:-1]]; new_blk = new_item | np.r_[True, ta[1:] != ta[:-1]]
idx = np.arange(tot); blk_start = np.maximum.accumulate(np.where(new_blk, idx, 0)); item_start = np.maximum.accumulate(np.where(new_item, idx, 0)); del ia, ta, new_blk, new_item
ob = np.lexsort((ts, uid, inv)); ib = inv[ob]; ub = uid[ob]
new_grp = np.r_[True, (ib[1:] != ib[:-1]) | (ub[1:] != ub[:-1])]; grp_start = np.maximum.accumulate(np.where(new_grp, idx, 0)); ident_b = ub != 0; del ib, ub, new_grp, ts, uid
ra = np.empty(tot, np.int64); ra[oa] = idx; rb = np.empty(tot, np.int64); rb[ob] = idx      # position of every row in orders A and B
bsA = blk_start[ra]; isA = item_start[ra]; gsB = grp_start[rb]; identR = ident_b[rb]; del blk_start, item_start, grp_start, ident_b
print("sorted", round(time.time() - t0), "s", flush=True)
def before(v):      # sum of v over the pool, per row (original order); v float64
    ca = np.concatenate([[0.0], np.cumsum(v[oa])]); out = ca[bsA] - ca[isA]; del ca
    cb = np.concatenate([[0.0], np.cumsum(v[ob])]); out -= np.where(identR, cb[rb] - cb[gsB], 0.0)
    return out
n = before(np.ones(tot)); has = n > 0.5; nn = np.maximum(n, 1); cols = {}
# --- user embedding of the audience
UE = np.concatenate([np.asarray(kit.flat(s, "user_emb", mmap=True)) for s in SP]).astype(np.float32)      # [feeds, 128]
u2 = (UE.astype(np.float64) ** 2).sum(1)[fidx]; snorm = before(np.sqrt(u2))
dot = np.zeros(tot); sq = np.zeros(tot)
def one(d):
    v = UE[:, d].astype(np.float64)[fidx]; b = before(v); return v * b, b * b
with ThreadPoolExecutor(8) as ex:
    for k, (a, b) in enumerate(ex.map(one, range(UE.shape[1]))):
        dot += a; sq += b
        if k % 16 == 0: print("emb dim", k, round(time.time() - t0), "s", flush=True)
cols["aud3_ucos"] = np.where(has & (u2 > 0) & (sq > 0), dot / np.sqrt(np.maximum(u2 * sq, 1e-9)), np.nan)
cols["aud3_uconc"] = np.where(has & (snorm > 0), np.sqrt(sq) / np.maximum(snorm, 1e-9), np.nan); del dot, sq, u2, snorm, UE
# --- in-feed percentile of f1 and f5 in earlier feeds
fstart = (np.cumsum(Mrow) * 0)      # placeholder, replaced below
fs = np.concatenate([np.repeat(np.cumsum(M[s]) - M[s] + off[i], M[s]) for i, s in enumerate(SP)])      # first row of the feed, per row
for k in ("f1", "f5"):
    x = np.concatenate([np.asarray(kit.flat(s, f"cand_{k}", mmap=True), dtype=np.float64) for s in SP])
    o = np.lexsort((x, fidx)); pos = np.empty(tot, np.int64); pos[o] = idx; r = (pos - fs) / np.maximum(Mrow - 1, 1)      # 0 = lowest in the feed, 1 = highest
    m = np.where(has, before(r) / nn, np.nan); cols[f"aud3_r{k[1]}_mean"] = m; cols[f"aud3_r{k[1]}_dev"] = r - m
    print(k, round(time.time() - t0), "s", flush=True)
names = list(cols); tr = slice(0, off[1])
for s in SP: os.makedirs(f"/root/work/s2feat/{s}", exist_ok=True)
Z = {s: np.zeros((N[s], len(names)), np.float16) for s in SP}
for j, nm in enumerate(names):
    x = cols.pop(nm); mu = np.nanmean(x[tr]); sd = np.nanstd(x[tr]) + 1e-6; line = [nm, f"mean {mu:.4f} std {sd:.4f}"]
    for i, s in enumerate(SP):
        xs = x[off[i]:off[i + 1]]; np.save(f"/root/work/s2feat/{s}/{nm}.npy", xs.astype(np.float32)); z = (xs - mu) / sd
        line.append(f"{s}: z mean {np.nanmean(z):+.2f} std {np.nanstd(z):.2f} nan {np.isnan(z).mean():.3f}"); Z[s][:, j] = np.clip(np.nan_to_num(z, nan=0.0), -8, 8).astype(np.float16)
    print(" | ".join(line), flush=True)
for s in SP:
    np.save(f"/root/work/prep/{s}/extra_aud3.npy", Z[s]); a2 = np.load(f"/root/work/prep/{s}/extra_aud2.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(f"/root/work/prep/{s}/extra_aud23.npy", mode="w+", dtype=np.float16, shape=(N[s], a2.shape[1] + len(names)))
    out[:, :a2.shape[1]] = a2; out[:, a2.shape[1]:] = Z[s]; out.flush(); del out
json.dump(names, open("/root/work/prep/extra_aud3.json", "w")); print("AUD3_DONE", round(time.time() - t0), "s")
