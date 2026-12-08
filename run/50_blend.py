#!/usr/bin/env python3
"""Final blend -> submission.  usage: python run/50_blend.py OUT.parquet NAME [NAME ...] [--pool2 W NAME,NAME,...] [--y1 WEIGHT]
--pool2: a second group of students (e.g. the hm variant) mixed as (1 - W) * z(group 1) + W * z(group 2) before --y1.
Per branch b in {train-only (pred), ft24, fte2}: B_b = z(mean_m z(score_m,b)), z = within-feed z-score.
final = 0.5 z(B_pred) + 0.25 z(B_ft24) + 0.25 z(B_fte2).  Val NDCG is printed from the out-of-fold fine-tune scores.
The file holds, for every (feed_id, item_id) of the test set, the within-feed rank of the final score (higher = better)."""
import os, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
W = os.environ.get("W", "/root/work"); FLAT = f"{W}/flat"; RUNS = f"{W}/runs"
args = sys.argv[1:]; Y1 = 0.0
if "--y1" in args: i = args.index("--y1"); Y1 = float(args[i + 1]); del args[i:i + 2]
P2W, P2 = 0.0, []
if "--pool2" in args: i = args.index("--pool2"); P2W = float(args[i + 1]); P2 = args[i + 2].split(","); del args[i:i + 3]
out, names = args[0], args[1:]

def feeds(split):
    t = pq.read_table(f"{FLAT}/{split}/feeds.parquet"); M = t["M"].to_numpy().astype(np.int64)
    return t, M, np.repeat(np.arange(len(M)), M)

def z(x, fid, M):
    m = np.bincount(fid, x) / M; d = x - m[fid]; sd = np.sqrt(np.bincount(fid, d * d) / M) + 1e-9; return d / sd[fid]

def branches(split, group, fid, M):
    br = {}
    for b, suf in (("to", "pred"), ("ft24", "ft24"), ("fte2", "fte2")):
        br[b] = z(np.mean([z(np.load(f"{RUNS}/{n}/{suf}_{split}.npy").astype(np.float64), fid, M) for n in group], 0), fid, M)
    return br, z(0.5 * br["to"] + 0.25 * br["ft24"] + 0.25 * br["fte2"], fid, M)

def build(split):
    _, M, fid = feeds(split)
    br, fin = branches(split, names, fid, M)
    if P2W > 0:
        fin = z((1 - P2W) * fin + P2W * branches(split, P2, fid, M)[1], fid, M)
    if Y1 > 0:   # second family (run/60_y1.sh): (1 - w) * ours + w * y1, both within-feed z-scored
        fin = (1 - Y1) * fin + Y1 * z(np.load(f"{W}/stage2/{split}.npy").astype(np.float64), fid, M)
    return fin, br, M, fid

def ndcg(s, y, M, fid):
    off = np.cumsum(M) - M; o = np.lexsort((y, -s, fid)); r = np.arange(len(s)) - np.repeat(off, M)
    disc = 1 / np.log2(np.arange(2, 400)); dcg = np.bincount(fid, y[o] * disc[r], len(M)); nc = np.bincount(fid, y, len(M)).astype(int)
    idcg = np.array([disc[:min(k, 30)].sum() for k in nc]); return np.where(nc > 0, dcg / np.maximum(idcg, 1e-9), 1.0).mean()
# NB: NDCG here = the competition metric as used in this repo (binary click relevance, mean over feeds)

v, vb, Mv, fv = build("val"); y = np.load(f"{FLAT}/val/cand_target.npy").astype(np.float64)
print(f"{len(names)} nets; val NDCG train-only {ndcg(vb['to'], y, Mv, fv):.5f}  ft24 {ndcg(vb['ft24'], y, Mv, fv):.5f}  "
      f"fte2 {ndcg(vb['fte2'], y, Mv, fv):.5f}  final {ndcg(v, y, Mv, fv):.5f}")
s, _, M, fid = build("test"); ft, _, _ = feeds("test")
off = np.cumsum(M) - M; key = np.random.default_rng(20261128).random(len(s)); o = np.lexsort((key, s, fid))
r = np.empty(len(s), np.float32); r[o] = (np.arange(len(s)) - np.repeat(off, M)).astype(np.float32)
item = np.load(f"{FLAT}/test/cand_item_id.npy")
t = pa.table({"feed_id": np.repeat(ft["feed_id"].to_numpy(), M).astype(np.int32), "item_id": item.astype(np.int32), "score": r})
pq.write_table(t, out, compression="zstd"); print("wrote", out, t.num_rows, "rows")
