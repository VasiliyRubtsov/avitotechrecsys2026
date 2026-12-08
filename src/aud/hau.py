"""Stage 2, candidate family "history audience" (hau).  For a candidate row (item i, feed time t, user u): the pool = history events with
item i in history snapshots of OTHER users' feeds made strictly EARLIER than t (all splits; timestamps are 128-s buckets).  Columns:
  hau_mcos{1,2}   mean cos(user_emb of u, user_emb of the snapshot owner) over the pool
  hau_cosm{1,2}   cos(user_emb of u, sum of unit user_emb over the pool)
  hau_conc{1,2}   |sum of unit user_emb| / pool size  (how alike the item's interactors are)
variant 1 = all history events, variant 2 = all but the most frequent event type.  No labels, no future, no snapshots of the same user
(user 0 = different people; their snapshots are never "own").
Output: prep/<split>/extra_hau.npy, prep/<split>/extra_aud2hau.npy (aud2 + hau), raw float32 in s2feat/<split>/hau_*.npy."""
import sys, os, json, time, threading, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/root/kit"); import kit
SP = ["train", "val", "test"]; t0 = time.time(); P = lambda *a: print(*a, "|", round(time.time() - t0), "s", flush=True)
NT = int(os.environ.get("NT", 5))
fe = {s: kit.read_feeds(s) for s in SP}
M = {s: fe[s]["M"].astype(np.int64) for s in SP}; H = {s: fe[s]["H"].astype(np.int64) for s in SP}
N = {s: int(M[s].sum()) for s in SP}; off = np.cumsum([0] + [N[s] for s in SP]); tot = int(off[-1])
nf = [len(M[s]) for s in SP]; foff = np.cumsum([0] + nf); NF = int(foff[-1])
fts = np.concatenate([np.asarray(fe[s]["timestamp"]).astype(np.int64) for s in SP]); t128 = (fts - fts.min()) // 128; assert t128.max() < 2 ** 15
fuid = np.concatenate([np.asarray(fe[s]["user_id"]).astype(np.int64) for s in SP]); uu, uidx, ucnt = np.unique(fuid, return_inverse=True, return_counts=True)
assert len(uu) < 2 ** 22; multi = (ucnt[uidx] >= 2) & (fuid != 0)      # feeds of identified users who have other feeds
Mall = np.concatenate([M[s] for s in SP])
item = np.concatenate([np.asarray(kit.flat(s, "cand_item_id", mmap=True)) for s in SP]); uniq, inv = np.unique(item, return_inverse=True); del item
assert len(uniq) < 2 ** 26; inv = inv.astype(np.int64); rfeed = np.repeat(np.arange(NF, dtype=np.int32), Mall)
qkey = (inv << 15) | t128[rfeed]; del inv; qo = np.argsort(qkey, kind="stable"); qs = qkey[qo]; del qkey; qfeed = rfeed[qo]; del rfeed
P("queries sorted", tot)
ei, ef, ew = [], [], []
for i, s in enumerate(SP):
    hi = kit.flat(s, "hist_item_id", mmap=True); et = kit.flat(s, "hist_event_type", mmap=True); assert len(hi) == int(H[s].sum())
    hf = np.repeat(np.arange(nf[i], dtype=np.int32) + np.int32(foff[i]), H[s]); CH = 50_000_000
    for a in range(0, len(hi), CH):
        x = np.asarray(hi[a:a + CH]); p = np.searchsorted(uniq, x); p[p == len(uniq)] = 0; ok = uniq[p] == x
        ei.append(p[ok].astype(np.int32)); ef.append(hf[a:a + CH][ok]); ew.append(np.asarray(et[a:a + CH])[ok].astype(np.int8))
    del hf
    P(s, "history events", len(hi), "kept so far", sum(len(a) for a in ei))
ei = np.concatenate(ei); ef = np.concatenate(ef); ew = np.concatenate(ew); NE = len(ei)
bc = np.bincount(ew, minlength=12); top = int(bc.argmax()); P("event types of kept entries", bc.tolist(), "top", top)
keyA = (ei.astype(np.int64) << 15) | t128[ef]; oa = np.argsort(keyA, kind="stable"); ka = keyA[oa]; del keyA; fa = ef[oa]; wa = (ew[oa] != top)
hiA = np.searchsorted(ka, qs, "left"); loA = np.searchsorted(ka, qs & ~np.int64(32767), "left"); del ka, oa
c2 = np.empty(NE + 1, np.int64); c2[0] = 0; np.cumsum(wa, out=c2[1:]); n1 = (hiA - loA).astype(np.float64); n2 = (c2[hiA] - c2[loA]).astype(np.float64); del c2
P("pool sizes done; rows with a pool", float((n1 > 0).mean()))
# own-user correction (identified users with several feeds): entries of the same (item, user) made earlier
sub = np.where(multi[ef])[0]; kB = (((ei[sub].astype(np.int64) << 22) | uidx[ef[sub]]) << 15) | t128[ef[sub]]; ob = np.argsort(kB, kind="stable"); kb = kB[ob]; del kB
fb = ef[sub][ob]; wb = (ew[sub][ob] != top); del sub, ob, ei, ew
qsel = np.where(multi[qfeed])[0]; q0 = (((qs[qsel] >> 15) << 22) | uidx[qfeed[qsel]]) << 15
lob = np.searchsorted(kb, q0, "left"); hib = np.searchsorted(kb, q0 | (qs[qsel] & 32767), "left"); cnt = hib - lob; keep = cnt > 0
rows = qsel[keep]; cnt = cnt[keep]; lob = lob[keep]; npair = int(cnt.sum()); pair_r = np.repeat(np.arange(len(rows)), cnt)
pair_e = np.repeat(lob, cnt) + (np.arange(npair) - np.repeat(np.cumsum(cnt) - cnt, cnt)); pair_feed = fb[pair_e]; pair_w2 = wb[pair_e].astype(np.float64); del kb, fb, wb, qsel, q0, lob, hib
n1[rows] -= np.bincount(pair_r, minlength=len(rows)); n2[rows] -= np.bincount(pair_r, weights=pair_w2, minlength=len(rows))
P("own-user rows", len(rows), "pairs", npair)
UE = np.concatenate([np.asarray(kit.flat(s, "user_emb", mmap=True)) for s in SP]).astype(np.float32); UE /= np.maximum(np.linalg.norm(UE, axis=1, keepdims=True), 1e-6)
acc = [np.zeros(tot) for _ in range(4)]; lock = threading.Lock(); done = [0]
def one(d):
    col = np.ascontiguousarray(UE[:, d]); v = np.take(col, fa); cs = np.empty(NE + 1); cs[0] = 0
    np.cumsum(v, dtype=np.float64, out=cs[1:]); q1 = np.take(cs, hiA) - np.take(cs, loA)
    v *= wa; np.cumsum(v, dtype=np.float64, out=cs[1:]); q2 = np.take(cs, hiA) - np.take(cs, loA); del cs, v
    pw = col[pair_feed].astype(np.float64)
    q1[rows] -= np.bincount(pair_r, weights=pw, minlength=len(rows)); q2[rows] -= np.bincount(pair_r, weights=pw * pair_w2, minlength=len(rows))
    u = np.take(col, qfeed).astype(np.float64)
    with lock:
        acc[0] += q1 * u; acc[1] += q1 * q1; acc[2] += q2 * u; acc[3] += q2 * q2; done[0] += 1
        if done[0] % 16 == 0: P("dims", done[0])
with ThreadPoolExecutor(NT) as ex: list(ex.map(one, range(UE.shape[1])))
del fa, wa, hiA, loA, UE
cols = {}
for v, (n, dot, sq) in enumerate([(n1, acc[0], acc[1]), (n2, acc[2], acc[3])], 1):
    has = n > 0.5; nn = np.maximum(n, 1); nrm = np.sqrt(np.maximum(sq, 1e-12))
    for nm, x in ((f"hau_mcos{v}", dot / nn), (f"hau_cosm{v}", dot / nrm), (f"hau_conc{v}", nrm / nn)):
        o = np.empty(tot, np.float32); o[qo] = np.where(has, x, np.nan); cols[nm] = o
    cols[f"hau_n{v}"] = np.empty(tot, np.float32); cols[f"hau_n{v}"][qo] = np.log1p(np.maximum(n, 0))
del acc, n1, n2, qo
names = [k for k in cols if "_n" not in k]; P("columns", names)
# diagnostic on the last 100k train feeds: NDCG when ranking by one column (NaN -> feed-neutral 0 after centring)
Mt = M["train"]; a0 = int(Mt[:-100000].sum()); y = np.asarray(kit.flat("train", "cand_target", mmap=True)[a0:N["train"]]); sz = Mt[-100000:]
rng = np.random.default_rng(0); print("ndcg random", float(np.mean(kit.ndcg_per_feed(rng.random(len(y)), y, sz))), flush=True)
for nm in list(cols):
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
    np.save(f"/root/work/prep/{s}/extra_hau.npy", Z[s]); a2 = np.load(f"/root/work/prep/{s}/extra_aud2.npy", mmap_mode="r")
    np.save(f"/root/work/prep/{s}/extra_aud2hau.npy", np.concatenate([np.asarray(a2), Z[s]], 1))
json.dump(names, open("/root/work/prep/extra_hau.json", "w")); P("HAU_DONE")
