#!/usr/bin/env python3
"""Starter kit: data access, the competition metric, an honest paired comparison, the submission writer.

Flat arrays (src/flatten.py builds them from the competition parquet):
  feeds.parquet            one row per feed: feed_id, timestamp, user_id, M (candidates), H (history events), cand_off, hist_off
  user_emb.npy             int8 [n_feeds, 128]
  cand_<name>.npy          one value per candidate, feeds concatenated: item_id, category_id, f1..f5, emb_idx, target (train / val),
                           pos (train: shown position)
  hist_<name>.npy          one value per history event, newest first inside a feed: item_id, category_id, event_type, event_source, emb_idx
The item-embedding table of a split: <data>/<split>/item_embeddings/{data.memmap, data.meta}; emb_idx points into the table of
the SAME split (join the splits by item_id, the tables share one vector space).

Sizes: train 3 151 208 feeds / 246.7 M candidates (06-14.09, 17-19.09), val 14 423 / 1.39 M (22.09, 24.09),
test 28 595 / 2.90 M (26-29.09).  Day number (Moscow) = (timestamp + 3 h) // 86400.
"""
import json, os

import numpy as np
import pyarrow as pa, pyarrow.parquet as pq

FLAT = os.environ.get("AVITO_FLAT", "/root/work/flat")
DATA = os.environ.get("AVITO_DATA", "/data/competition")


def read_feeds(split):
    t = pq.read_table(f"{FLAT}/{split}/feeds.parquet")
    return {c: t[c].to_numpy() for c in t.column_names}


def flat(split, name, mmap=False):
    return np.load(f"{FLAT}/{split}/{name}.npy", mmap_mode="r" if mmap else None)


def item_table(split):
    d = f"{DATA}/{split}/item_embeddings"; meta = json.load(open(f"{d}/data.meta"))
    return np.memmap(f"{d}/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def ndcg_per_feed(scores, targets, sizes):
    """The competition metric per feed: binary gains, the whole list, ties broken pessimistically, a feed without clicks = 1."""
    scores = np.asarray(scores, np.float64); targets = np.asarray(targets, np.float64); sizes = np.asarray(sizes); n = len(sizes)
    off = np.cumsum(sizes) - sizes; fid = np.repeat(np.arange(n), sizes)
    order = np.lexsort((targets, -scores, fid)); st = targets[order]
    pos = np.arange(len(order)) - np.repeat(off, sizes); disc = 1.0 / np.log2(pos + 2.0)
    dcg = np.bincount(fid, weights=st * disc, minlength=n); npos = np.bincount(fid, weights=targets, minlength=n)
    idcg = np.bincount(fid, weights=(pos < np.repeat(npos, sizes)) * disc, minlength=n)
    out = np.ones(n); ok = idcg > 0; out[ok] = dcg[ok] / idcg[ok]
    return out


def paired(scores_a, scores_b, targets, sizes, label=""):
    """NDCG(a) - NDCG(b) with its standard error over feeds.  |difference| < 2 errors = not distinguishable from noise.
    If `a` was chosen as the best of K variants on these same feeds, expect a spurious gain of about error * sqrt(2 ln K)."""
    d = ndcg_per_feed(scores_a, targets, sizes) - ndcg_per_feed(scores_b, targets, sizes)
    m, e = d.mean(), d.std() / np.sqrt(len(d))
    print(f"{label} difference {m:+.5f} +- {e:.5f} (z {m / max(e, 1e-12):+.1f}, feeds {len(d)})")
    return m, e


def raw_signal(feature, targets, sizes, bins=5):
    """The first look at a hypothesis: click rate by within-feed quantile of the feature (does it order clicks INSIDE a feed?)."""
    fid = np.repeat(np.arange(len(sizes)), sizes); off = np.cumsum(sizes) - sizes
    order = np.lexsort((feature, fid)); rank = np.empty(len(order)); rank[order] = np.arange(len(order)) - off[fid[order]]
    q = np.minimum((rank / np.maximum(sizes[fid], 1) * bins).astype(int), bins - 1)
    for b in range(bins):
        m = q == b; print(f"  within-feed quantile {b + 1}/{bins}: rows {int(m.sum()):,}, click rate {100 * targets[m].mean():.3f} %")
    auc = ndcg_per_feed(feature, targets, sizes).mean(); print(f"  NDCG of the feature alone {auc:.5f}, of minus the feature {ndcg_per_feed(-np.asarray(feature, np.float64), targets, sizes).mean():.5f}")


def write_submission(test_scores, out_path):
    """test_scores: one value per test candidate in the flat order (higher = better)."""
    f = read_feeds("test"); M = f["M"].astype(np.int64); s = np.asarray(test_scores, np.float64)
    assert len(s) == M.sum() and np.isfinite(s).all()
    fid = np.repeat(np.arange(len(M)), M); off = np.cumsum(M) - M
    key = np.random.default_rng(0).random(len(s)); order = np.lexsort((key, s, fid))
    rank = np.empty(len(s), np.float32); rank[order] = (np.arange(len(s)) - np.repeat(off, M)).astype(np.float32)
    t = pa.table({"feed_id": np.repeat(f["feed_id"], M).astype(np.int32), "item_id": flat("test", "cand_item_id").astype(np.int32), "score": rank})
    tmpl = pq.read_table(f"{DATA}/sample_submission.parquet"); assert t.num_rows == tmpl.num_rows
    pq.write_table(t, out_path); print("written", out_path, t.num_rows, "rows")


if __name__ == "__main__":      # smoke test: what the raw fields are worth on val
    f = read_feeds("val"); M = f["M"].astype(np.int64); y = flat("val", "cand_target").astype(np.float64)
    rng = np.random.default_rng(0); print(f"val: {len(M):,} feeds, {len(y):,} candidates, click rate {100 * y.mean():.2f} %")
    print(f"random order: NDCG {ndcg_per_feed(rng.random(len(y)), y, M).mean():.5f}")
    for k in range(1, 6):
        x = flat("val", f"cand_f{k}").astype(np.float64); print(f"f{k}: NDCG {ndcg_per_feed(x, y, M).mean():.5f} / reversed {ndcg_per_feed(-x, y, M).mean():.5f}")
    paired(flat("val", "cand_f5").astype(np.float64), rng.random(len(y)), y, M, "f5 against random:")
