#!/usr/bin/env python3
"""Fine-tune a pretrained y1 model on val by the fixed user folds (kit/val_fold.npy): out-of-fold val scores + test scores
(mean of the 5 fold models).  The recipe (lr, epochs) is fixed by arguments, never chosen per fold.
Usage: python finetune.py --ckpt runs/X/ema.pt --name X_ft [--lr 1e-4 --epochs 4 --bs 128 --mix 0]
"""
import argparse, copy, json, math, os, sys, time

import numpy as np
import torch

sys.path.insert(0, "/root/work")
import y1
from y1 import Split, Net, feats, loss_fn, predict, ndcg, loader, train_batches, to_dev, kit

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=float, default=4)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--wd", type=float, default=0.02)
ap.add_argument("--mix", type=float, default=0.0)      # train random-order feeds mixed in, as a multiple of the val part
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--loss", default="")
ap.add_argument("--test", type=int, default=1)
ap.add_argument("--ema", type=float, default=0.0)
ap.add_argument("--self", dest="selfw", type=float, default=0.0)   # weight of the pretrained model's own soft targets
ap.add_argument("--extra", default="")                                # name of an extra val/test-only column set (prep_extra.py)
ap.add_argument("--freeze", default="")
ap.add_argument("--drop", type=float, default=-1.0)                       # >= 0: dropout during val fine-tuning (default: as in the checkpoint)
ap.add_argument("--foldby", default="user")                             # user: kit/val_fold.npy (5 folds); day: train on one val day, score the other (2 folds)
ap.add_argument("--hold", type=int, default=0)                            # 1: also score the train hold-out with every fold model (transfer check; needs no --extra)                               # comma list of parameter-name prefixes to freeze
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = True
ck = torch.load(a.ckpt, map_location="cuda")
cfg = argparse.Namespace(**ck["cfg"])
if a.loss:
    cfg.loss = a.loss
cfg.distill = 0.0; cfg.dmse = 0.0
if a.drop >= 0:
    cfg.drop = a.drop
out_dir = f"{y1.WORK}/runs/{a.name}"; os.makedirs(out_dir, exist_ok=True)
va, te = Split("val"), Split("test")
tr = Split("train") if (a.mix > 0 or a.hold) else None
if getattr(cfg, "extra", ""):      # the checkpoint was trained with extra candidate columns (stage 2): load them for every split used
    for sp in [va, te] + ([tr] if tr is not None else []):
        sp.extra = np.load(f"{y1.PREP}/{sp.name}/extra_{cfg.extra}.npy", mmap_mode="r")
fold = np.load("/root/kit/val_fold.npy").astype(np.int64)
assert len(fold) == va.n
if a.foldby == "day":
    fold = (va.day > 20719).astype(np.int64)
NF = int(fold.max()) + 1
all_ids = np.arange(va.n)
base = Net(ck["nx"], cfg).cuda(); base.load_state_dict(ck["model"])
s0 = predict(base, va, all_ids, cfg); n0 = ndcg(s0, va, all_ids)
if a.extra:      # new input columns, zero-initialised: the model starts from exactly the pretrained function
    va.extra = np.load(f"{y1.PREP}/val/extra_{a.extra}.npy", mmap_mode="r"); te.extra = np.load(f"{y1.PREP}/test/extra_{a.extra}.npy", mmap_mode="r")
    k = va.extra.shape[1]; F0 = len(cfg.use_cols); n0b = F0 + y1.n_dyn(cfg); n1b = n0b + k
    sd = ck["model"]; w = sd["inp.0.weight"]; w2 = torch.zeros(w.shape[0], 3 * n1b, device=w.device, dtype=w.dtype)
    for blk in range(3):
        w2[:, blk * n1b: blk * n1b + F0] = w[:, blk * n0b: blk * n0b + F0]
        w2[:, blk * n1b + F0 + k: (blk + 1) * n1b] = w[:, blk * n0b + F0: (blk + 1) * n0b]
    sd = dict(sd); sd["inp.0.weight"] = w2
    base = Net(3 * n1b, cfg).cuda(); base.load_state_dict(sd)
    chk = predict(base, va, all_ids[:2000], cfg); print("extra columns:", k, "| check same function:", float(np.abs(chk - s0[:len(chk)]).max()), flush=True)
print(f"before fine-tuning: val {n0.mean():.5f}", flush=True)
if a.selfw > 0:
    va.teacher = s0; cfg.distill = a.selfw
    if tr is not None:
        tr.teacher = None
oof = np.zeros_like(s0); test = np.zeros(int(te.M.sum()), np.float32)
if a.hold:
    hold_all = y1.holdout_ids(tr); hold_eval = hold_all[np.random.default_rng(1).permutation(len(hold_all))[:20000]]; hold_eval.sort()
    h0 = ndcg(predict(base, tr, hold_eval, cfg), tr, hold_eval); hsum = 0; print(f"hold before: {h0.mean():.5f}", flush=True)
voff = np.cumsum(va.M) - va.M
if tr is not None:
    rnd = np.where((tr.prand > 0.5) & (tr.day >= tr.day.max() - 2))[0]
t0 = time.time()
for k in range(NF):
    torch.manual_seed(a.seed * 10 + k); rng = np.random.default_rng(a.seed * 10 + k)
    model = copy.deepcopy(base)
    ema = copy.deepcopy(base).requires_grad_(False) if a.ema > 0 else None
    tr_ids = all_ids[fold != k]; te_ids = all_ids[fold == k]
    if a.freeze:
        for n, p in model.named_parameters():
            if any(n.startswith(z) for z in a.freeze.split(",")):
                p.requires_grad_(False)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and p.requires_grad]; nodecay = [p for n, p in model.named_parameters() if p.ndim < 2 and p.requires_grad]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=nodecay, weight_decay=0)], lr=a.lr, betas=(0.9, 0.98))
    steps_ep = math.ceil(len(tr_ids) / a.bs); total = int(steps_ep * a.epochs); it = 0
    ep = 0
    while it < total:
        its = [iter(loader(va, train_batches(va, tr_ids, a.bs, rng), cfg.hcap, workers=6, use_cols=cfg.use_cols))]
        if tr is not None:
            sub = rng.choice(rnd, int(len(tr_ids) * a.mix), replace=False)
            its.append(iter(loader(tr, train_batches(tr, sub, a.bs, rng), cfg.hcap, workers=6, use_cols=cfg.use_cols)))
        alive = [True] * len(its); j = 0
        while any(alive) and it < total:
            src = j % len(its); j += 1
            if not alive[src]:
                continue
            try:
                b = next(its[src])
            except StopIteration:
                alive[src] = False; continue
            model.train()
            b = to_dev(b, "cuda"); f = feats(b, cfg)
            if src == 0:
                for g in opt.param_groups:
                    g["lr"] = a.lr * 0.5 * (1 + math.cos(math.pi * it / total)) * min(1.0, (it + 1) / 20)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(b, f)
            loss = loss_fn(s, b, f["cmask"], cfg)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(pm, 1 - a.ema)
            if src == 0:
                it += 1
        ep += 1
    m = ema if ema is not None else model
    sk = predict(m, va, te_ids, cfg)
    dst, _, _ = y1._ragged(voff[te_ids], va.M[te_ids]); oof[dst] = sk
    if a.test:
        test += predict(m, te, np.arange(te.n), cfg) / NF
    if a.hold:
        hk = predict(m, tr, hold_eval, cfg); hsum = hsum + hk / NF; dk = ndcg(hk, tr, hold_eval) - h0
        print(f"   fold {k} model on train hold-out: {dk.mean():+.5f} +- {dk.std() / np.sqrt(len(dk)):.5f}", flush=True)
    print(f"fold {k}: before {n0[te_ids].mean():.5f} after {ndcg(sk, va, te_ids).mean():.5f}  ({time.time() - t0:.0f}s)", flush=True)
n1 = ndcg(oof, va, all_ids)
d = n1 - n0
Mv = va.M
for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 301)):
    mm = (Mv >= lo) & (Mv < hi); print(f"   M [{lo},{hi}): before {n0[mm].mean():.4f} after {n1[mm].mean():.4f} gain {d[mm].mean():+.4f} +- {d[mm].std() / np.sqrt(mm.sum()):.4f}", flush=True)
print(f"OOF val {n1.mean():.5f}  (before {n0.mean():.5f}, gain {d.mean():+.5f} +- {d.std() / np.sqrt(len(d)):.5f})", flush=True)
if a.hold:
    dh = ndcg(hsum, tr, hold_eval) - h0; print(f"HOLD after val fine-tuning (mean of 5 fold models): {(h0 + dh).mean():.5f}  change {dh.mean():+.5f} +- {dh.std() / np.sqrt(len(dh)):.5f}", flush=True)
np.save(f"{out_dir}/val.npy", oof); np.save(f"{out_dir}/val_before.npy", s0)
if a.test:
    np.save(f"{out_dir}/test.npy", test)
with open(f"{y1.WORK}/runs/results_ft.tsv", "a") as fh:
    fh.write(f"{a.name}\t{n1.mean():.5f}\t{n0.mean():.5f}\t{json.dumps(vars(a))}\n")
