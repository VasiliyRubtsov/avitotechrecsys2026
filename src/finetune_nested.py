#!/usr/bin/env python3
"""Nested fine-tune on val for second-level models (TASK05, agent D).

  python src/finetune_nested.py NAME [NAME ...] --tag ft24 --train_days 20720 20721       (branch ft24: 4 epochs, feeds of 24.09)
  python src/finetune_nested.py NAME [NAME ...] --tag fte2 --epochs 2                     (branch fte2: 2 epochs, both days)

Same recipe as src/finetune.py (same 5 user folds, 3 seeds per model), but with two more kinds of models:
  * pair models  M(a,b), a < b: fine-tuned on the 3 folds other than a and b, predict folds a and b.  -> <tag>n_val.npy,
    float32 [n_cands, 5]: column b of a row of fold a = score of M(a,b) (trained without the row's own fold AND without
    fold b).  Column a of a row of fold a = the ordinary out-of-fold score (model without fold a only), copied from
    <tag>_val.npy, which finetune.py wrote before.
  * full model: fine-tuned on all val feeds -> <tag>full_test.npy (mean of the seeds).
A second-level model that is tested on fold b trains on the rows of the other folds with column b as the base score: nothing
that produced its inputs has seen fold b.
"""
import argparse, os, sys, time

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Split, ndcg
from finetune import NEW_EXTRAS, ENC_EXTRAS, build_extras, fold_model, standardise, sub_ndcg
from model import predict

RUNS = os.environ.get("AVITO_RUNS", "/root/work/runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--extras_lr_mult", type=float, default=10.0); ap.add_argument("--base_lr_mult", type=float, default=1.0)
    ap.add_argument("--max_feeds", type=int, default=128); ap.add_argument("--max_cands", type=int, default=8192)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--tag", default="ft")
    ap.add_argument("--train_days", type=int, nargs="*", default=None)
    ap.add_argument("--enc", action="store_true"); ap.add_argument("--no_full", action="store_true")
    a = ap.parse_args()
    a.freeze, a.soft, a.more = False, None, list(NEW_EXTRAS) + (ENC_EXTRAS if a.enc else [])
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device(a.device)
    cache = {}
    for name in a.names:
        out = f"{RUNS}/{name}"
        need_pairs = not os.path.exists(f"{out}/{a.tag}n_val.npy")
        need_full = not a.no_full and not os.path.exists(f"{out}/{a.tag}full_test.npy")
        if not (need_pairs or need_full):
            print(f"{name}: {a.tag} nested outputs exist, skip"); continue
        ck = torch.load(f"{out}/final.pt", map_location=dev, weights_only=False)
        key = str(ck["recipe"]["inputs"])
        if key not in cache:
            cache.clear()
            val, test = Split("val", ck["recipe"]["inputs"], dev), Split("test", ck["recipe"]["inputs"], dev)
            xv, names_x = build_extras("val", val.sizes, a.more); xt, _ = build_extras("test", test.sizes, a.more)
            xv, st = standardise(xv); xt, _ = standardise(xt, st)
            val.extras, test.extras = torch.from_numpy(xv).to(dev), torch.from_numpy(xt).to(dev)
            print(f"extras ({len(names_x)}): {names_x}")
            cache[key] = (val, test)
        val, test = cache[key]
        groups = val.user_ids.astype(np.int64)
        groups = np.where(groups == 0, -1 - np.arange(len(groups)), groups)
        folds = [ho for _, ho in GroupKFold(n_splits=a.folds).split(np.arange(val.n_feeds), groups=groups)]
        fold_of = np.empty(val.n_feeds, np.int64)
        for k, ho in enumerate(folds):
            fold_of[ho] = k
        row_fold = np.repeat(fold_of, val.sizes)
        day = (val.timestamp.astype(np.int64) + 3 * 3600) // 86400
        ok_day = np.ones(val.n_feeds, bool) if not a.train_days else np.isin(day, a.train_days)
        t0 = time.time()
        if need_pairs:
            oof = np.load(f"{out}/{a.tag}_val.npy")
            P = np.zeros((val.n_cands, a.folds), np.float32)
            for k in range(a.folds):
                P[row_fold == k, k] = oof[row_fold == k]
            for i in range(a.folds):
                for j in range(i + 1, a.folds):
                    tr = np.where((fold_of != i) & (fold_of != j) & ok_day)[0]
                    ho = np.sort(np.concatenate([folds[i], folds[j]]))
                    s = np.zeros(val.n_cands, np.float32)
                    for sd in range(a.seeds):
                        m = fold_model(ck, val, tr, 100000 + 1000 * (a.folds * i + j) + sd, a)
                        s += predict(m, val, ho) / a.seeds
                        del m
                    P[row_fold == i, j] = s[row_fold == i]; P[row_fold == j, i] = s[row_fold == j]
                    print(f"[{name}] {a.tag} pair ({i},{j}): fold {i} {sub_ndcg(s, val, folds[i]):.5f} (one-out {sub_ndcg(oof, val, folds[i]):.5f})  "
                          f"fold {j} {sub_ndcg(s, val, folds[j]):.5f} (one-out {sub_ndcg(oof, val, folds[j]):.5f})  "
                          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            np.save(f"{out}/{a.tag}n_val.npy", P)
            nd = [ndcg(np.where(row_fold == b, 0, P[:, b]), val.targets, val.sizes) for b in range(a.folds)]
            print(f"[{name}] {a.tag} nested saved; one-out OOF {ndcg(oof, val.targets, val.sizes):.5f}", flush=True)
        if need_full:
            ts = np.zeros(test.n_cands, np.float32)
            tr = np.where(ok_day)[0]
            for sd in range(a.seeds):
                m = fold_model(ck, val, tr, 900000 + sd, a)
                ts += predict(m, test) / a.seeds
                del m
            np.save(f"{out}/{a.tag}full_test.npy", ts)
            old = np.load(f"{out}/{a.tag}_test.npy")
            print(f"[{name}] {a.tag} full model saved; corr with the mean of the fold models on test {np.corrcoef(ts, old)[0, 1]:.4f}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
