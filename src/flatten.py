#!/usr/bin/env python3
"""Flatten the nested competition parquet into flat numpy arrays (agent D, own implementation).

Output layout, ``<out>/<split>/``:
  feeds.parquet            one row per feed, in (part file, row) order:
                           feed_id, timestamp, user_id, M, H, cand_off, hist_off
  user_emb.npy             int8 [n_feeds, 128]
  cand_<name>.npy          one value per candidate, feeds concatenated:
                           item_id, category_id, f1..f5, emb_idx, target (train/val), pos (train)
  hist_<name>.npy          one value per history event (newest first inside a feed):
                           item_id, category_id, event_type, event_source, emb_idx
The item-embedding memmap stays where it is (``<data>/<split>/item_embeddings``).

Usage: python src/flatten.py --data /data/competition --out /root/work/flat [--splits train val test]
"""
import argparse, glob, os, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CAND = {"item_id": ("item_id", np.int32), "category_id": ("category_id", np.int8),
        "f1": ("f1", np.float32), "f2": ("f2", np.float32), "f3": ("f3", np.float32),
        "f4": ("f4", np.float32), "f5": ("f5", np.float32),
        "emb_idx": ("item_id__embedding_idx", np.int32),
        "target": ("target", np.int8), "pos": ("pos", np.int16)}
HIST = {"item_id": ("history__item_id", np.int32), "category_id": ("history__category_id", np.int8),
        "event_type": ("history__event_type", np.int8), "event_source": ("history__event_source", np.int8),
        "emb_idx": ("history__item_id__embedding_idx", np.int32)}


def _flat(col):
    """A list column as (flat values, per-row lengths)."""
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    lengths = np.asarray(arr.value_lengths().fill_null(0)).astype(np.int64)
    return np.asarray(arr.flatten()), lengths


def read_part(path):
    t = pq.read_table(path)
    names = set(t.column_names)
    out = {"feed_id": np.asarray(t["feed_id"]), "timestamp": np.asarray(t["timestamp"]),
           "user_id": np.asarray(t["user_id"])}
    ue, ul = _flat(t["user_embedding"])
    assert (ul == 128).all(), path
    out["user_emb"] = ue.reshape(-1, 128).astype(np.int8)
    M = H = None
    for k, (src, dt) in CAND.items():
        if src not in names:
            continue
        v, l = _flat(t[src])
        if M is None:
            M = l
        assert np.array_equal(M, l), (path, src)
        if k == "pos":
            assert v.min() >= 0 and v.max() < 32768, (path, v.min(), v.max())
        out["cand_" + k] = v.astype(dt)
    for k, (src, dt) in HIST.items():
        v, l = _flat(t[src])
        if H is None:
            H = l
        assert np.array_equal(H, l), (path, src)
        out["hist_" + k] = v.astype(dt)
    out["M"], out["H"] = M, H
    return out


def flatten(data, out, split, threads):
    files = sorted(glob.glob(f"{data}/{split}/impressions/*.parquet"))
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(read_part, files))
    d = f"{out}/{split}"
    os.makedirs(d, exist_ok=True)
    keys = [k for k in parts[0] if k.startswith(("cand_", "hist_")) or k == "user_emb"]
    for k in keys:
        np.save(f"{d}/{k}.npy", np.concatenate([p[k] for p in parts]))
        for p in parts:
            p[k] = None
    M = np.concatenate([p["M"] for p in parts]); H = np.concatenate([p["H"] for p in parts])
    feeds = pa.table({
        "feed_id": np.concatenate([p["feed_id"] for p in parts]),
        "timestamp": np.concatenate([p["timestamp"] for p in parts]),
        "user_id": np.concatenate([p["user_id"] for p in parts]),
        "M": M.astype(np.int32), "H": H.astype(np.int32),
        "cand_off": np.concatenate([[0], np.cumsum(M)[:-1]]).astype(np.int64),
        "hist_off": np.concatenate([[0], np.cumsum(H)[:-1]]).astype(np.int64),
    })
    pq.write_table(feeds, f"{d}/feeds.parquet")
    print(f"{split}: {len(M):,} feeds, {M.sum():,} candidates, {H.sum():,} history events, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/competition")
    ap.add_argument("--out", default="/root/work/flat")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    for s in a.splits:
        flatten(a.data, a.out, s, a.threads)
