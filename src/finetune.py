#!/usr/bin/env python3
"""Fine-tune a trained member on the labelled validation days (agent D implementation).

  python src/finetune.py NAME [NAME ...] [--folds 5 --seeds 3 --epochs 4]

For each member ($AVITO_RUNS/NAME/final.pt): 5 folds grouped by user (each user-0 feed is its own group),
3 seeds per fold, 4 epochs of AdamW (lr 5e-5, cosine, warmup 30) on clicks only, EMA(0.99) weights predict.
The model gets the third domain row and a zero-initialised branch with extra inputs that exist for val/test
only (item history counts by event type, within-feed transforms, co-visitation). Outputs per member:
ft_val.npy (out-of-fold: each val row is scored only by models that never saw its user) and ft_test.npy
(mean of all fold x seed models).
"""
import argparse, copy, math, os, sys, time

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import FEAT, Split, feat, ndcg
from model import PAD_LOGIT, Ranker, predict

RUNS = os.environ.get("AVITO_RUNS", "/root/work/runs")
BASE_EXTRAS = ["it_hist_all_luo"] + [f"it_hist_et{e}_luo" for e in range(1, 11)] + ["seq_cv_invd20", "seq_cv_pop"]
# agent-D signals (see EXPERIMENTS.md): the item's f5 path in other val/test feeds + time-split history counts.
# On v0 (single model) they lift the fine-tuned OOF val NDCG from 0.3932 to 0.3952.
NEW_EXTRAS = ["tj_nx_has", "tj_nx_d", "tj_nx_sign", "tj_nx_lgap", "tj_nlater", "tj_pv_has", "tj_pv_d", "tj_pv_lgap", "tj_last_d",
              "it_hist_bef_all", "it_hist_aftp_all", "it_hist_aftp_et1", "it_hist_aftp_et2"]
# scores of the self-supervised trajectory encoder (src/encoder.py); used with `--enc` (tag "fte" by convention)
ENC_EXTRAS = ["enc_fe_z", "enc_new_z", "enc_fe_raw", "enc_new_raw", "enc_hmax_raw"]


def build_extras(split, sizes, more=()):
    """Extras matrix for val/test: raw columns + within-feed rank / signed-log z / gap-to-max of two of them."""
    cols, names = [], []
    for n in list(BASE_EXTRAS) + list(more):
        if os.path.exists(f"{FEAT}/{split}/{n}.npy"):
            cols.append(feat(split, n).astype(np.float32)); names.append(n)
    fid = np.repeat(np.arange(len(sizes)), sizes)
    off = np.cumsum(sizes) - sizes
    for n in ("it_hist_all_luo", "seq_cv_invd20"):
        if n not in names:
            continue
        x = np.log1p(np.maximum(cols[names.index(n)], 0)).astype(np.float64)
        order = np.lexsort((x, fid))
        rk = np.empty(len(x)); rk[order] = np.arange(len(x)) - np.repeat(off, sizes)
        mean = np.bincount(fid, x) / sizes
        sd = np.sqrt(np.maximum(np.bincount(fid, x * x) / sizes - mean ** 2, 0))
        z = (x - mean[fid]) / (sd[fid] + 1e-4)
        mx = np.maximum.reduceat(x, off)
        cols += [(rk / np.maximum(sizes[fid] - 1, 1)).astype(np.float32),
                 (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32), (x - mx[fid]).astype(np.float32)]
        names += [n + "_rk", n + "_zsl", n + "_gap"]
    return np.stack(cols, 1), names


def standardise(v, stats=None):
    if stats is None:
        logc = (np.nanmin(v, 0) >= 0) & (np.nanmax(v, 0) > 20)
    else:
        logc = stats["logc"]
    v = v.copy()
    v[:, logc] = np.log1p(np.maximum(v[:, logc], 0))
    if stats is None:
        stats = dict(logc=logc, mean=np.nanmean(v, 0), std=np.nanstd(v, 0) + 1e-6)
    return np.nan_to_num(np.clip((v - stats["mean"]) / stats["std"], -6, 6), nan=0.0).astype(np.float32), stats


def mean_listwise(scores, target, mask):
    logp = torch.log_softmax(scores.masked_fill(~mask, PAD_LOGIT), 1)
    n = target.sum(1)
    per = -(target * logp).sum(1) / n.clamp_min(1)
    w = (n > 0).float()
    return (per * w).sum() / w.sum().clamp_min(1e-6)


def soft_listwise(scores, target, mask, soft, w, scale):
    """Listwise CE toward (1-w) * clicks/n + w * softmax(scale * soft) — soft = pooled train-only scores (no val label in them)."""
    logp = torch.log_softmax(scores.masked_fill(~mask, PAD_LOGIT), 1)
    n = target.sum(1, keepdim=True)
    t = torch.softmax((scale * soft).masked_fill(~mask, PAD_LOGIT), 1) * mask
    tgt = (1 - w) * target / n.clamp_min(1) + w * t
    ok = (n.squeeze(1) > 0).float()
    return (-(tgt * logp).sum(1) * ok).sum() / ok.sum().clamp_min(1e-6)


def fold_model(ck, val, feeds, seed, a):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Ranker(ck["cfg"]).to(val.device)
    model.load_state_dict(ck["model"])
    if val.extras is not None:
        model.add_extras(val.extras.shape[1])
    model.use_val_domain(); model.train()
    named = list(model.named_parameters())
    head = ("ft_mlp.", "domain.") if a.freeze else ("ft_mlp.",)
    groups = [{"params": [p for n, p in named if not n.startswith(head)], "mult": a.base_lr_mult},
              {"params": [p for n, p in named if n.startswith(head)], "mult": a.extras_lr_mult}]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.02)
    spe = len(val.plan(feeds, a.max_cands, a.max_feeds)); total = spe * a.epochs
    ema, step = None, 0
    for _ in range(a.epochs):
        for fb in val.plan(feeds, a.max_cands, a.max_feeds, rng):
            lr = a.lr * min(1.0, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
            for g in opt.param_groups:
                g["lr"] = lr * g["mult"]
            b = val.gather(fb)
            dense = model.dense(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(b, dense)
            if a.soft:
                loss = soft_listwise(s, b["target"], b["cmask"], val.soft[b["crow"]].float(), a.soft_w, a.soft_scale)
            else:
                loss = mean_listwise(s, b["target"], b["cmask"])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step >= int(0.5 * spe):
                if ema is None:
                    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
                ema.update_parameters(model)
            step += 1
    m = ema.module; m.infer_domain = 2
    return m


def sub_ndcg(scores, split, feeds):
    feeds = np.sort(feeds)
    rows = np.concatenate([np.arange(o, o + m) for o, m in zip(split.cand_off[feeds], split.sizes[feeds])])
    return ndcg(scores[rows], split.targets[rows], split.sizes[feeds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--extras_lr_mult", type=float, default=10.0)
    ap.add_argument("--base_lr_mult", type=float, default=1.0, help="learning-rate multiplier of the pre-trained weights (0 with --freeze)")
    ap.add_argument("--freeze", action="store_true", help="train only the extras branch and the domain row")
    ap.add_argument("--soft", default=None, help="npy with a teacher score per val candidate (pooled train-only predictions)")
    ap.add_argument("--soft_w", type=float, default=0.5); ap.add_argument("--soft_scale", type=float, default=1.3)
    ap.add_argument("--max_feeds", type=int, default=128); ap.add_argument("--max_cands", type=int, default=8192)
    ap.add_argument("--no_extras", action="store_true"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="ft"); ap.add_argument("--more", nargs="*", default=None, help="extra input files (default: NEW_EXTRAS; pass nothing for none)")
    ap.add_argument("--enc", action="store_true", help="add the trajectory-encoder scores to the extras")
    ap.add_argument("--alt_feat", default=None, help="alternative feature directory (e.g. private-like inputs): the held-out fold "
                    "is ALSO predicted with val inputs/extras read from it -> <tag>_val.<alt_tag>.npy (training is unchanged)")
    ap.add_argument("--alt_tag", default="stale"); ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--train_days", type=int, nargs="*", default=None, help="train only on val feeds of these Moscow day numbers "
                    "(e.g. 20720 = 24 Sep, whose future pool is contiguous like test); every val feed is still predicted out of fold")
    a = ap.parse_args()
    if a.freeze:
        a.base_lr_mult = 0.0
    if a.more is None:
        a.more = NEW_EXTRAS
    if a.enc:
        a.more = list(a.more) + ENC_EXTRAS
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device(a.device)
    cache = {}
    for name in a.names:
        out = f"{RUNS}/{name}"
        if os.path.exists(f"{out}/{a.tag}_test.npy"):
            print(f"{name}: {a.tag}_test.npy exists, skip"); continue
        ck = torch.load(f"{out}/final.pt", map_location=dev, weights_only=False)
        key = str(ck["recipe"]["inputs"])
        if key not in cache:
            cache.clear()
            val, test = Split("val", ck["recipe"]["inputs"], dev), Split("test", ck["recipe"]["inputs"], dev)
            if not a.no_extras:
                xv, names_x = build_extras("val", val.sizes, a.more); xt, _ = build_extras("test", test.sizes, a.more)
                xv, st = standardise(xv); xt, _ = standardise(xt, st)
                val.extras, test.extras = torch.from_numpy(xv).to(dev), torch.from_numpy(xt).to(dev)
                print(f"extras ({len(names_x)}): {names_x}")
            alt = None
            if a.alt_feat:
                import data as _data
                global FEAT
                keep = FEAT; _data.FEAT = FEAT = a.alt_feat
                alt = Split("val", ck["recipe"]["inputs"], dev)
                if not a.no_extras:
                    xa, _ = build_extras("val", alt.sizes, a.more); xa, _ = standardise(xa, st)
                    alt.extras = torch.from_numpy(xa).to(dev)
                _data.FEAT = FEAT = keep
            cache[key] = (val, test, alt)
        val, test, alt = cache[key]
        if a.soft and getattr(val, "soft", None) is None:
            val.soft = torch.from_numpy(np.load(a.soft).astype(np.float32)).to(dev)
        groups = val.user_ids.astype(np.int64)
        groups = np.where(groups == 0, -1 - np.arange(len(groups)), groups)
        folds = list(GroupKFold(n_splits=a.folds).split(np.arange(val.n_feeds), groups=groups))
        base = Ranker(ck["cfg"]).to(dev); base.load_state_dict(ck["model"]); base.infer_domain = ck.get("infer_domain", 1)
        before = predict(base, val)
        vs = np.zeros(val.n_cands, np.float32); ts = np.zeros(test.n_cands, np.float32); va = np.zeros(val.n_cands, np.float32)
        t0 = time.time()
        for k, (tr, ho) in enumerate(folds):
            if a.train_days:
                d = (val.timestamp[tr].astype(np.int64) + 3 * 3600) // 86400
                tr = tr[np.isin(d, a.train_days)]
            for s in range(a.seeds):
                m = fold_model(ck, val, tr, 1000 * k + s, a)
                vs += predict(m, val, ho) / a.seeds
                if not a.no_test:
                    ts += predict(m, test) / (a.folds * a.seeds)
                if alt is not None:
                    va += predict(m, alt, ho) / a.seeds
                del m
            print(f"[{name}] fold {k}: held-out {sub_ndcg(before, val, ho):.5f} -> {sub_ndcg(vs, val, ho):.5f} "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)
        v0, v1 = ndcg(before, val.targets, val.sizes), ndcg(vs, val.targets, val.sizes)
        print(f"[{name}] val NDCG train-only {v0:.5f} -> fine-tuned OOF {v1:.5f}", flush=True)
        np.save(f"{out}/{a.tag}_val.npy", vs); np.save(f"{out}/{a.tag}_test.npy", ts)
        if alt is not None:
            np.save(f"{out}/{a.tag}_val.{a.alt_tag}.npy", va)
            print(f"[{name}] fine-tuned OOF with alternative val inputs [{a.alt_tag}] {ndcg(va, val.targets, val.sizes):.5f}", flush=True)
        with open(f"{out}/log.txt", "a") as f:
            f.write(f"finetune[{a.tag}] val train-only {v0:.5f} -> OOF {v1:.5f}\n")


if __name__ == "__main__":
    main()
