#!/usr/bin/env python3
"""Item-trajectory inputs: how the item-level feature f5 of a candidate moves in OTHER feeds (agent D idea).

f5 is an item-level statistic that the platform updates a few times a day (it correlates with the item's
click rate), f4 is the item's age. A candidate's item usually occurs in other feeds too, so for a row
(item, t, f5) we can look at the item's nearest observation after t and before t in a pool of feeds:
  tj_nx_has, tj_nx_d (f5_next - f5), tj_nx_sign, tj_nx_lgap (log1p hours), tj_nlater (log1p count within 24h),
  tj_pv_has, tj_pv_d (f5 - f5_prev), tj_pv_lgap, tj_last_d (f5 at the item's last pool observation - f5).
Observations in the row's own feed and in feeds of the same logged-in user are skipped. No labels are read.

Pool: val/test rows look at val+test feeds (both are ~7k random-order feeds per day). For train rows the
pool is a random subset of train feeds thinned to the same density (default 1/36) -> same feature distribution.
  python src/feats_traj.py eval          # val, test
  python src/feats_traj.py train [--thin 36]
"""
import os, sys, time

import numba as nb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import FEAT, flat, read_feeds

NAMES = ("tj_nx_has", "tj_nx_d", "tj_nx_sign", "tj_nx_lgap", "tj_nlater", "tj_pv_has", "tj_pv_d", "tj_pv_lgap", "tj_last_d")
HORIZON = 96 * 3600


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


@nb.njit(parallel=True, cache=True)
def _traj(q_item, q_ts, q_user, q_fkey, q_f5, p_item, p_ts, p_user, p_fkey, p_f5, uniq, first, count, out, horizon, q_hz):
    """Pool rows are sorted by (item, ts). For each query row scan the item's pool rows.
    q_hz: per-row forward horizon in seconds (<= horizon); the backward look always uses `horizon`."""
    for r in nb.prange(len(q_item)):
        k = np.searchsorted(uniq, q_item[r])
        for c in range(9):
            out[r, c] = 0.0
        if k >= len(uniq) or uniq[k] != q_item[r]:
            continue
        lo = first[k]; hi = lo + count[k]
        t = q_ts[r]; u = q_user[r]; fk = q_fkey[r]; v = q_f5[r]
        # position of the first pool row with ts > t
        a = lo; b = hi
        while a < b:
            m = (a + b) // 2
            if p_ts[m] <= t:
                a = m + 1
            else:
                b = m
        nxt = -1; nlater = 0; last = -1
        for j in range(a, hi):
            if p_fkey[j] == fk or (u != 0 and p_user[j] == u):
                continue
            if p_ts[j] - t > q_hz[r]:
                break
            if nxt < 0:
                nxt = j
            if p_ts[j] - t <= 86400:
                nlater += 1
            last = j
        if nxt >= 0:
            d = p_f5[nxt] - v
            out[r, 0] = 1.0; out[r, 1] = d; out[r, 2] = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
            out[r, 3] = np.log1p((p_ts[nxt] - t) / 3600.0); out[r, 4] = np.log1p(nlater)
            out[r, 8] = p_f5[last] - v
        for j in range(a - 1, lo - 1, -1):
            if p_fkey[j] == fk or (u != 0 and p_user[j] == u) or p_ts[j] >= t:
                continue
            if t - p_ts[j] > horizon:
                break
            out[r, 5] = 1.0; out[r, 6] = v - p_f5[j]; out[r, 7] = np.log1p((t - p_ts[j]) / 3600.0)
            break


def rows_of(split, feed_sel=None, key_base=0):
    f = read_feeds(split)
    M = f["M"].astype(np.int64)
    fid = np.repeat(np.arange(len(M)), M)
    d = dict(item=flat(split, "cand_item_id"), ts=f["timestamp"].astype(np.int64)[fid], user=f["user_id"].astype(np.int64)[fid],
             fkey=(fid + key_base).astype(np.int64), f5=flat(split, "cand_f5"))
    if feed_sel is not None:
        m = feed_sel[fid]
        d = {k: v[m] for k, v in d.items()}
    return d


def make_pool(parts):
    p = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    o = np.lexsort((p["ts"], p["item"]))
    p = {k: np.ascontiguousarray(v[o]) for k, v in p.items()}
    uniq, first, count = np.unique(p["item"], return_index=True, return_counts=True)
    return p, uniq, first.astype(np.int64), count.astype(np.int64)


def query(q, pool):
    p, uniq, first, count = pool
    out = np.zeros((len(q["item"]), 9), np.float32)
    hz = q["hz"] if "hz" in q else np.full(len(q["item"]), HORIZON, np.int64)
    _traj(q["item"], q["ts"], q["user"], q["fkey"], q["f5"].astype(np.float32), p["item"], p["ts"], p["user"], p["fkey"],
          p["f5"].astype(np.float32), uniq, first, count, out, HORIZON, hz)
    return out


def feed_horizons(n_feeds, seed):
    """Forward horizon per train feed. POOL_HZ=1: uniform on (0, 96 h) — a test row sees the rest of the 4-day test
    period, i.e. a uniform share of the horizon; otherwise the full 96 h for every feed."""
    if os.environ.get("POOL_HZ", "0") == "1":
        return np.random.default_rng(seed + 101).uniform(0, HORIZON, n_feeds).astype(np.int64)
    return np.full(n_feeds, HORIZON, np.int64)


def density(feed_ts, pool_ts, hz, keep=1.0):
    """tj_dens per feed: log1p(number of pool feeds with ts in (t, t + hz]) / 10 — how much future the row could see."""
    pool_ts = np.sort(pool_ts.astype(np.int64)); t = feed_ts.astype(np.int64)
    n = np.searchsorted(pool_ts, t + hz, side="right") - np.searchsorted(pool_ts, t, side="right")
    return (np.log1p(n * keep) / 10.0).astype(np.float32)


def density_back(feed_ts, pool_ts, keep=1.0):
    """tj_densb per feed: log1p(number of pool feeds in the 96 h BEFORE the feed) / 10 — how much past the row could see."""
    pool_ts = np.sort(pool_ts.astype(np.int64)); t = feed_ts.astype(np.int64)
    n = np.searchsorted(pool_ts, t, side="left") - np.searchsorted(pool_ts, t - HORIZON, side="left")
    return (np.log1p(n * keep) / 10.0).astype(np.float32)


def save(split, out):
    os.makedirs(f"{FEAT}/{split}", exist_ok=True)
    for i, n in enumerate(NAMES):
        np.save(f"{FEAT}/{split}/{n}.npy", np.ascontiguousarray(out[:, i]))
    log(f"{split}: has_next {out[:, 0].mean():.3f} has_prev {out[:, 5].mean():.3f} P(nx_d>0|has) "
        f"{(out[:, 2] > 0).sum() / max(out[:, 0].sum(), 1):.3f} mean nx gap h {np.expm1(out[out[:, 0] > 0, 3]).mean():.1f}")


NAMES2 = ("tj2_fc_has", "tj2_fc_d", "tj2_fc_lgap", "tj2_mx_d", "tj2_mn_d", "tj2_up_share", "tj2_n48", "tj2_pmx_d", "tj2_pmn_d")


@nb.njit(parallel=True, cache=True)
def _traj2(q_item, q_ts, q_user, q_fkey, q_f5, p_item, p_ts, p_user, p_fkey, p_f5, uniq, first, count, out, horizon, q_hz):
    """Richer view of the item's f5 path: first later observation whose f5 differs (delta, gap), max / min of
    f5 over the later observations within the horizon (relative to now), share of up-moves among consecutive later
    observations, number of pool observations within +-48 h, max / min of f5 over the earlier observations."""
    for r in nb.prange(len(q_item)):
        for c in range(9):
            out[r, c] = 0.0
        k = np.searchsorted(uniq, q_item[r])
        if k >= len(uniq) or uniq[k] != q_item[r]:
            continue
        lo = first[k]; hi = lo + count[k]
        t = q_ts[r]; u = q_user[r]; fk = q_fkey[r]; v = q_f5[r]
        a = lo; b = hi
        while a < b:
            m = (a + b) // 2
            if p_ts[m] <= t:
                a = m + 1
            else:
                b = m
        mx = -9.0; mn = 9.0; prev = v; ups = 0.0; moves = 0.0; n48 = 0.0; fc = False
        for j in range(a, hi):
            if p_fkey[j] == fk or (u != 0 and p_user[j] == u):
                continue
            dt = p_ts[j] - t
            if dt > q_hz[r]:
                break
            x = p_f5[j]
            if dt <= 172800:
                n48 += 1.0
            if not fc and x != v:
                fc = True
                out[r, 0] = 1.0; out[r, 1] = x - v; out[r, 2] = np.log1p(dt / 3600.0)
            if x > mx:
                mx = x
            if x < mn:
                mn = x
            if x != prev:
                moves += 1.0
                if x > prev:
                    ups += 1.0
                prev = x
        if mx > -8.0:
            out[r, 3] = mx - v; out[r, 4] = mn - v
        if moves > 0:
            out[r, 5] = ups / moves
        pmx = -9.0; pmn = 9.0
        for j in range(a - 1, lo - 1, -1):
            if p_fkey[j] == fk or (u != 0 and p_user[j] == u) or p_ts[j] >= t:
                continue
            dt = t - p_ts[j]
            if dt > horizon:
                break
            if dt <= 172800:
                n48 += 1.0
            x = p_f5[j]
            if x > pmx:
                pmx = x
            if x < pmn:
                pmn = x
        if pmx > -8.0:
            out[r, 7] = v - pmx; out[r, 8] = v - pmn
        out[r, 6] = np.log1p(n48)


def query2(q, pool):
    p, uniq, first, count = pool
    out = np.zeros((len(q["item"]), 9), np.float32)
    _traj2(q["item"], q["ts"], q["user"], q["fkey"], q["f5"].astype(np.float32), p["item"], p["ts"], p["user"], p["fkey"],
           p["f5"].astype(np.float32), uniq, first, count, out, HORIZON,
           q["hz"] if "hz" in q else np.full(len(q["item"]), HORIZON, np.int64))
    return out


def save2(split, out):
    for i, n in enumerate(NAMES2):
        np.save(f"{FEAT}/{split}/{n}.npy", np.ascontiguousarray(out[:, i]))
    log(f"{split}: tj2 first-change share {out[:, 0].mean():.3f}")


if __name__ == "__main__":
    nb.set_num_threads(int(os.environ.get("FEAT_THREADS", "40")))
    what = sys.argv[1]
    if what == "dens_eval":      # tj_dens for val/test rows (pool = val + test feeds); optional KEEP factor for thinned pools
        keep = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
        fv, ft_ = read_feeds("val"), read_feeds("test"); pts = np.concatenate([fv["timestamp"], ft_["timestamp"]])
        only = sys.argv[3].split(",") if len(sys.argv) > 3 else ["val", "test"]
        for s_, f_ in (("val", fv), ("test", ft_)):
            if s_ not in only:
                continue
            d = density(f_["timestamp"], pts, HORIZON, keep); os.makedirs(f"{FEAT}/{s_}", exist_ok=True)
            p_ = f"{FEAT}/{s_}/tj_dens.npy"
            if os.path.islink(p_): os.remove(p_)
            np.save(p_, np.repeat(d, f_["M"].astype(np.int64)))
            pb_ = f"{FEAT}/{s_}/tj_densb.npy"
            if os.path.islink(pb_): os.remove(pb_)
            np.save(pb_, np.repeat(density_back(f_["timestamp"], pts, keep), f_["M"].astype(np.int64)))
            log(f"{s_}: pool feeds ahead, quantiles {np.quantile(np.expm1(d * 10), [0, .1, .5, .9, 1]).round(0).tolist()}")
        sys.exit(0)
    if what == "eval":
        qv, qt = rows_of("val", key_base=10_000_000), rows_of("test", key_base=20_000_000)
        pool = make_pool([qv, qt])
        save("val", query(qv, pool)); save("test", query(qt, pool))
        save2("val", query2(qv, pool)); save2("test", query2(qt, pool))
    else:
        thin = int(sys.argv[sys.argv.index("--thin") + 1]) if "--thin" in sys.argv else 36
        f = read_feeds("train")
        sel = np.random.default_rng(int(os.environ.get("POOL_SEED", "7"))).random(len(f["M"])) < 1.0 / thin
        seed = int(os.environ.get("POOL_SEED", "7")); M = f["M"].astype(np.int64)
        hz = feed_horizons(len(M), seed)
        os.makedirs(f"{FEAT}/train", exist_ok=True)
        d = density(f["timestamp"], f["timestamp"][sel], hz)
        np.save(f"{FEAT}/train/tj_dens.npy", np.repeat(d, M)); np.save(f"{FEAT}/train/hz_feed.npy", hz)
        db = density_back(f["timestamp"], f["timestamp"][sel]); np.save(f"{FEAT}/train/tj_densb.npy", np.repeat(db, M))
        log(f"train: pool feeds behind, quantiles {np.quantile(np.expm1(db * 10), [0, .1, .5, .9, 1]).round(0).tolist()}")
        log(f"train: pool feeds ahead, quantiles {np.quantile(np.expm1(d * 10), [0, .1, .5, .9, 1]).round(0).tolist()}")
        if "--dens-only" in sys.argv:
            sys.exit(0)
        pool = make_pool([rows_of("train", sel)])
        log(f"train pool: {sel.sum():,} feeds, {len(pool[0]['item']):,} rows")
        qtr = rows_of("train"); qtr["hz"] = np.repeat(hz, M)
        save("train", query(qtr, pool))
        if "--no2" not in sys.argv:
            save2("train", query2(qtr, pool))
    log("done")
