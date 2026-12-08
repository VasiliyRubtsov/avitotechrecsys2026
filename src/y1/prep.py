#!/usr/bin/env python3
"""Build one float16 candidate-feature matrix per split: /root/work/prep/<split>/xc.npy  [N, F], plus spec.json.

Columns: f1..f5, three "no data" flags for f1..f3, every ready feature in /root/work/feat/<split> that exists in ALL three
splits, and an `enc_has` flag.  Transform (fitted on a train subsample, reused for val/test): heavy-tailed non-negative
columns -> log1p, then standardise, clip to +-8, NaN -> 0.
Usage: python prep.py [fit] [train] [val] [test]
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "/root/kit")
import kit

FEAT = "/root/work/feat"
OUT = "/root/work/prep"
RAW = ["f1", "f2", "f3", "f4", "f5"]
CHUNK = 4_000_000


def feat_names():
    s = None
    for sp in ("train", "val", "test"):
        n = {f[:-4] for f in os.listdir(f"{FEAT}/{sp}") if f.endswith(".npy")}
        s = n if s is None else s & n
    return sorted(s)


def col(split, name):
    if name in RAW:
        return np.load(f"{kit.FLAT}/{split}/cand_{name}.npy", mmap_mode="r")
    return np.load(f"{FEAT}/{split}/{name}.npy", mmap_mode="r")


def fit_one(name):
    x = np.asarray(col("train", name)[::41], dtype=np.float64)
    fin = np.isfinite(x)
    nan_share = 1 - fin.mean()
    x = x[fin]
    q = np.quantile(x, [0, 0.01, 0.5, 0.99, 1])
    log = bool(q[0] >= 0 and q[4] > 30 and name not in RAW)
    if log:
        x = np.log1p(x)
    lo, hi = np.quantile(x, [0.0005, 0.9995])
    xc = np.clip(x, lo, hi)
    return dict(name=name, log=log, mean=float(xc.mean()), std=float(xc.std() + 1e-6), lo=float(lo), hi=float(hi),
                nan=float(nan_share), q=[float(v) for v in q])


def fit():
    names = RAW + feat_names()
    with ThreadPoolExecutor(32) as ex:
        spec = list(ex.map(fit_one, names))
    os.makedirs(OUT, exist_ok=True)
    json.dump(spec, open(f"{OUT}/spec.json", "w"), indent=1)
    for s in spec:
        print(f"{s['name']:22s} log={int(s['log'])} mean={s['mean']:.4f} std={s['std']:.4f} nan={s['nan']:.3f} q={np.round(s['q'], 4).tolist()}")
    return spec


def columns(spec):
    return [s["name"] for s in spec] + ["f1_miss", "f2_miss", "f3_miss", "enc_has"]


def do_chunk(args):
    split, a, b = args
    spec = json.load(open(f"{OUT}/spec.json"))
    names = columns(spec)
    out = np.lib.format.open_memmap(f"{OUT}/{split}/xc.npy", mode="r+")
    blk = np.zeros((b - a, len(names)), np.float32)
    for j, s in enumerate(spec):
        x = np.asarray(col(split, s["name"])[a:b], dtype=np.float32)
        if s["name"] == "f1":
            blk[:, names.index("f1_miss")] = np.abs(x - 0.01786) < 2e-5
        if s["name"] == "f2":
            blk[:, names.index("f2_miss")] = x == 0
        if s["name"] == "f3":
            blk[:, names.index("f3_miss")] = np.abs(x - 0.01613) < 2e-5
        if s["name"] == "enc_fe_raw":
            blk[:, names.index("enc_has")] = np.isfinite(x)
        if s["log"]:
            x = np.log1p(np.maximum(x, 0))
        x = (np.clip(x, s["lo"], s["hi"]) - s["mean"]) / s["std"]
        blk[:, j] = np.nan_to_num(np.clip(x, -8, 8), nan=0.0)
    out[a:b] = blk.astype(np.float16)
    out.flush()
    return b - a


def build(split):
    t0 = time.time()
    spec = json.load(open(f"{OUT}/spec.json"))
    names = columns(spec)
    n = len(col(split, "f1"))
    os.makedirs(f"{OUT}/{split}", exist_ok=True)
    out = np.lib.format.open_memmap(f"{OUT}/{split}/xc.npy", mode="w+", dtype=np.float16, shape=(n, len(names)))
    del out
    json.dump(names, open(f"{OUT}/columns.json", "w"))
    jobs = [(split, a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]
    with ProcessPoolExecutor(min(24, len(jobs))) as ex:
        done = sum(ex.map(do_chunk, jobs))
    print(f"{split}: {done:,} rows x {len(names)} cols, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "fit":
            fit()
        else:
            build(a)
