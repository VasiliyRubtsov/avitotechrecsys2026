#!/usr/bin/env python3
"""Probability that a train feed was shown in random order (agent D implementation).

Train mixes production-ordered feeds with (unflagged) uniformly shuffled ones — the regime of val/test.
1. Proxy of the production order: LightGBM regression of the within-feed position rank on the model's
   63 computed dense columns + an item-level mean position rank. Cross-fitted over 2 halves of the feeds,
   so EVERY feed gets an out-of-sample statistic.
2. Per feed: z = spearman(proxy, pos) * sqrt(M-1)  (~N(0,1) under random order) and the share of missing
   positions (production feeds have more holes).
3. Per feed-size bin: 2-component mixture on (z, log(gap_share+0.01)) fitted by EM with the random
   component's z fixed to N(0,1); p_random = posterior of the random component.
Output: $AVITO_EXPLORE (default /root/work/explore/p_random.npy) + z.npy, gap_share.npy.
Runs on CPU (torch threads) so that it can share the box with a GPU training run.
"""
import os, sys, time

import lightgbm as lgb
import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Split, flat
from model import dense_block

OUT = os.path.dirname(os.environ.get("AVITO_EXPLORE", "/root/work/explore/p_random.npy"))
DEV = os.environ.get("EXPLORE_DEVICE", "cpu")
THREADS = int(os.environ.get("EXPLORE_THREADS", "40"))
N_ENC, N_FIT = 150_000, 150_000
BINS = (5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 301)
PARAMS = dict(objective="regression", learning_rate=0.1, num_leaves=255, min_data_in_leaf=200, feature_fraction=0.9,
              bagging_fraction=0.5, bagging_freq=1, num_threads=THREADS, verbose=-1)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def ranks(x, mask):
    """0-based within-row ranks of the real entries of a padded [B, M] tensor."""
    x = x.masked_fill(~mask, float("inf"))
    return x.argsort(1).argsort(1).float()


def spearman(a, b, mask):
    ra, rb = ranks(a, mask), ranks(b, mask)
    w = mask.float(); n = w.sum(1, keepdim=True)
    ma, mb = (ra * w).sum(1, keepdim=True) / n, (rb * w).sum(1, keepdim=True) / n
    da, db = (ra - ma) * w, (rb - mb) * w
    return (da * db).sum(1) / ((da ** 2).sum(1) * (db ** 2).sum(1)).sqrt().clamp_min(1e-9)


def prank_of(b):
    """Within-feed rank of the position scaled to [0,1], padded [B, M]."""
    r = ranks(b["pos"].float(), b["cmask"])
    return r / (b["size"].float()[:, None] - 1).clamp_min(1)


def em(z, g, iters=500, floor=0.05):
    pi = 0.15; mu, s = np.median(z) + 0.5, np.std(z)
    ar, br = np.quantile(g, 0.2), np.std(g); ap, bp = np.median(g), np.std(g)
    for _ in range(iters):
        a = pi * norm.pdf(z) * norm.pdf(g, ar, br)
        b = (1 - pi) * norm.pdf(z, mu, s) * norm.pdf(g, ap, bp)
        r = a / (a + b + 1e-300); w = 1 - r
        pi = r.mean()
        mu = (w * z).sum() / w.sum(); s = max(np.sqrt((w * (z - mu) ** 2).sum() / w.sum()), floor)
        ar = (r * g).sum() / r.sum(); br = max(np.sqrt((r * (g - ar) ** 2).sum() / r.sum()), floor)
        ap = (w * g).sum() / w.sum(); bp = max(np.sqrt((w * (g - ap) ** 2).sum() / w.sum()), floor)
    return r, dict(pi=pi, mu=mu, s=s, ar=ar, br=br, ap=ap, bp=bp)


def main():
    torch.set_num_threads(THREADS)
    os.makedirs(OUT, exist_ok=True)
    tr = Split("train", device=DEV)
    item = torch.from_numpy(flat("train", "cand_item_id")).to(DEV)
    n = tr.n_feeds
    rng = np.random.default_rng(11)
    fold = rng.integers(0, 2, n)                       # feed -> half
    z = np.full(n, np.nan, np.float32)
    n_items = int(item.max()) + 1

    def collect(feeds, enc=None, want_y=True):
        X, Y = [], []
        for fb in tr.plan(feeds, 65536, 1024):
            b = tr.gather(fb, with_pos=True)
            d = dense_block(b)[b["cmask"]]
            if enc is not None:
                it = item[b["crow"][b["cmask"]]].long()
                d = torch.cat([d, enc[0][it][:, None], enc[1][it][:, None]], 1)
            X.append(d.cpu().numpy())
            if want_y:
                Y.append(prank_of(b)[b["cmask"]].cpu().numpy())
        return np.concatenate(X), (np.concatenate(Y) if want_y else None)

    models, encs = [], []
    for k in (0, 1):                                   # model k is fitted on half k, scores half 1-k
        mine = np.where(fold == k)[0]
        pick = rng.choice(mine, N_ENC + N_FIT, replace=False)
        enc_f, fit_f = np.sort(pick[:N_ENC]), np.sort(pick[N_ENC:])
        s = torch.zeros(n_items, device=DEV); c = torch.zeros(n_items, device=DEV)
        for fb in tr.plan(enc_f, 65536, 1024):
            b = tr.gather(fb, with_pos=True)
            it = item[b["crow"][b["cmask"]]].long()
            s.index_add_(0, it, prank_of(b)[b["cmask"]]); c.index_add_(0, it, torch.ones_like(it, dtype=torch.float32))
        enc = (torch.where(c > 0, s / c.clamp_min(1), torch.full_like(s, float("nan"))), c)
        X, Y = collect(fit_f, enc)
        log(f"fold {k}: fit matrix {X.shape}")
        m = lgb.train(PARAMS, lgb.Dataset(X, Y), num_boost_round=400)
        models.append(m); encs.append(enc)
        del X, Y
    done = 0
    for k in (0, 1):
        other = np.where(fold == 1 - k)[0]
        for fb in tr.plan(other, 65536, 1024):
            b = tr.gather(fb, with_pos=True)
            mask = b["cmask"]
            d = dense_block(b)[mask]
            it = item[b["crow"][mask]].long()
            d = torch.cat([d, encs[k][0][it][:, None], encs[k][1][it][:, None]], 1)
            pred = torch.zeros(mask.shape, device=DEV)
            pred[mask] = torch.from_numpy(models[k].predict(d.cpu().numpy(), num_threads=THREADS)).float().to(DEV)
            rho = spearman(pred, b["pos"].float(), mask)
            z[fb] = (rho * (b["size"].float() - 1).sqrt()).cpu().numpy()
            done += len(fb)
        log(f"scored half {1-k}: {done:,} feeds")
    np.save(f"{OUT}/z.npy", z)
    pos = flat("train", "cand_pos").astype(np.int64)
    last = np.maximum.reduceat(pos, tr.cand_off)
    gap = (last + 1 - tr.sizes) / (last + 1)
    np.save(f"{OUT}/gap_share.npy", gap.astype(np.float32))
    p = np.full(n, np.nan, np.float32)
    g = np.log(gap + 0.01)
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        mm = (tr.sizes >= lo) & (tr.sizes < hi) & np.isfinite(z)
        r, par = em(z[mm].astype(np.float64), g[mm])
        p[mm] = r
        log(f"bin [{lo},{hi}): {mm.sum():,} feeds, P(random) mean {r.mean():.4f}, >0.5: {(r > 0.5).sum():,}, "
            f"prod z mean {par['mu']:.2f} sd {par['s']:.2f}, gap rand {par['ar']:.2f} prod {par['ap']:.2f}")
    np.save(f"{OUT}/p_random.npy", p)
    big = tr.sizes >= 50
    log(f"saved. feeds>=50 cands: {big.sum():,}; p>0.5: {((p > 0.5) & big).sum():,}; p>0.9: {((p > 0.9) & big).sum():,}")


if __name__ == "__main__":
    main()
