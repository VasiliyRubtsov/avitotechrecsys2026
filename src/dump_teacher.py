#!/usr/bin/env python3
"""Teacher file for distillation: mean logit of several click-label members on every train candidate,
centred within each feed (agent D).

  python src/dump_teacher.py --out /root/work/teachers/t_v1.npy NAME [NAME ...]

Each member's train scores are also cached in its run folder (train_scores.npy, float16) so that
teachers can be re-averaged later without re-scoring.
"""
import argparse, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Split
from model import Ranker, predict
from train import load_explore

RUNS = os.environ.get("AVITO_RUNS", "/root/work/runs")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0"); a = ap.parse_args()
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    train, key, tot = None, None, None
    for name in a.names:
        cache = f"{RUNS}/{name}/train_scores.npy"
        if os.path.exists(cache):
            s = np.load(cache).astype(np.float32)
        else:
            ck = torch.load(f"{RUNS}/{name}/final.pt", map_location=dev, weights_only=False)
            k = str(ck["recipe"]["inputs"])
            if k != key:
                train = None; torch.cuda.empty_cache()
                train = Split("train", ck["recipe"]["inputs"], dev, host_inputs=True); key = k
                p = torch.from_numpy(load_explore(train.sizes)).to(dev)
                train.dmix = torch.stack([1 - p, p, torch.zeros_like(p)], 1)
            m = Ranker(ck["cfg"]).to(dev); m.load_state_dict(ck["model"])
            s = predict(m, train)
            np.save(cache, s.astype(np.float16))
            del m
        tot = s if tot is None else tot + s
        print(f"{name}: scored", flush=True)
    t = tot / len(a.names)
    f_sizes = np.load(f"{os.environ.get('AVITO_FLAT', '/root/work/flat')}/train/cand_item_id.npy", mmap_mode="r").shape[0]
    import pyarrow.parquet as pq
    M = pq.read_table(f"{os.environ.get('AVITO_FLAT', '/root/work/flat')}/train/feeds.parquet")["M"].to_numpy().astype(np.int64)
    fid = np.repeat(np.arange(len(M)), M)
    t = t - (np.bincount(fid, t) / M)[fid]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.save(a.out, t.astype(np.float32))
    print(f"teacher of {len(a.names)} members -> {a.out}")


if __name__ == "__main__":
    main()
