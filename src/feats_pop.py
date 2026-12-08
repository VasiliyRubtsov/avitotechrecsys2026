#!/usr/bin/env python3
"""Popularity inputs (agent D implementation; definitions follow the public hivaze write-up).

  python src/feats_pop.py counts     # it_hist_all_luo, it_hist_et{1..10}_luo   (train, val, test)
  python src/feats_pop.py exposure   # xp_imp                                   (train, val, test)
  python src/feats_pop.py covis      # seq_cv_invd20, seq_cv_pop, seq_cv_norm    (train, val, test)

counts   occurrences of the candidate item in the history snapshots of ALL feeds of all splits, minus the
         occurrences that sit in LATER snapshots of the SAME user (those contain the feed's own clicks).
exposure times the item was a train candidate: before the row's day (train rows) / in all train (val, test).
covis    co-visitation of the candidate with the feed's history items inside other users' history sequences
         (window 20, weight 0.95^history_pos / distance, 3000 most recent occurrences). Sources: per user the
         latest train snapshot (all snapshots of user 0) + val/test snapshots strictly earlier than the feed;
         train rows of day d only see train feeds of days < d. Sequences of the same user are skipped.
No labels are read anywhere.
"""
import os, sys, time

import numba as nb
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import FEAT, flat, read_feeds

SPLITS = ("train", "val", "test")
N_TYPES = 10


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def save(split, name, arr):
    os.makedirs(f"{FEAT}/{split}", exist_ok=True)
    np.save(f"{FEAT}/{split}/{name}.npy", np.ascontiguousarray(arr, dtype=np.float32))


def day_of(ts):
    return (ts.astype(np.int64) + 3 * 3600) // 86400      # Moscow day number


def n_items():
    return int(max(max(int(flat(s, "cand_item_id", True).max()), int(flat(s, "hist_item_id", True).max()))
                   for s in SPLITS)) + 1


# ----------------------------------------------------------------------------- counts
def counts():
    N = n_items()
    glob = np.zeros((N_TYPES + 1, N), np.int32)
    users = []
    for s in SPLITS:
        it = flat(s, "hist_item_id"); et = flat(s, "hist_event_type")
        glob[0] += np.bincount(it, minlength=N).astype(np.int32)
        for e in range(1, N_TYPES + 1):
            glob[e] += np.bincount(it[et == e], minlength=N).astype(np.int32)
        users.append(read_feeds(s)["user_id"])
    u, c = np.unique(np.concatenate(users), return_counts=True)
    multi = u[(c >= 2) & (u > 0)]
    log(f"global counts done; {len(multi):,} users with >=2 feeds")
    hist = []
    for s in SPLITS:
        f = read_feeds(s)
        owner = np.repeat(f["user_id"], f["H"])
        keep = np.isin(owner, multi)
        hist.append(pl.DataFrame({"user": owner[keep], "item": flat(s, "hist_item_id")[keep],
                                  "th": np.repeat(f["timestamp"], f["H"])[keep],
                                  "et": flat(s, "hist_event_type")[keep]}))
    hist = pl.concat(hist)
    log(f"later-history table: {len(hist):,} rows")
    for s in SPLITS:
        f = read_feeds(s)
        owner = np.repeat(f["user_id"], f["M"])
        rows = np.flatnonzero(np.isin(owner, multi))
        items = flat(s, "cand_item_id")
        cand = pl.DataFrame({"row": rows, "user": owner[rows], "item": items[rows],
                             "tc": np.repeat(f["timestamp"], f["M"])[rows]})
        j = (cand.lazy().join(hist.lazy(), on=["user", "item"], how="inner").filter(pl.col("th") > pl.col("tc"))
             .group_by("row").agg([pl.len().alias("n0")] + [(pl.col("et") == e).sum().alias(f"n{e}")
                                                           for e in range(1, N_TYPES + 1)]).collect())
        jr = j["row"].to_numpy()
        for e in range(N_TYPES + 1):
            v = glob[e][items].astype(np.float32)
            v[jr] -= j[f"n{e}"].to_numpy().astype(np.float32)
            save(s, "it_hist_all_luo" if e == 0 else f"it_hist_et{e}_luo", v)
        log(f"{s}: {len(jr):,} candidate rows corrected for later same-user snapshots")


# ----------------------------------------------------------------------------- time-split counts
@nb.njit(parallel=True, cache=True)
def _count_before(q_key, keys, out):
    for i in nb.prange(len(q_key)):
        k = q_key[i]
        lo = np.searchsorted(keys, (k >> 32) << 32)
        hi = np.searchsorted(keys, k, side="right")
        out[i] = hi - lo


def counts_time():
    """it_hist_bef_{all,et1..4}: occurrences of the item in history snapshots (all users, all splits) taken at or
    before the feed's own timestamp; it_hist_aft_* = leave-user-out total minus that (snapshots taken later, without
    the same user's). Splits the popularity count into 'known by now' and 'what happened afterwards'."""
    for e in range(0, 5):
        ks = []
        for s in SPLITS:
            f = read_feeds(s)
            it = flat(s, "hist_item_id"); th = np.repeat(f["timestamp"], f["H"])
            if e:
                m = flat(s, "hist_event_type") == e
                it, th = it[m], th[m]
            ks.append((it.astype(np.int64) << 32) | th.astype(np.int64))
        keys = np.sort(np.concatenate(ks))
        nm = "all" if e == 0 else f"et{e}"
        for s in SPLITS:
            f = read_feeds(s)
            q = (flat(s, "cand_item_id").astype(np.int64) << 32) | np.repeat(f["timestamp"], f["M"]).astype(np.int64)
            out = np.zeros(len(q), np.float32)
            _count_before(q, keys, out)
            luo = np.load(f"{FEAT}/{s}/it_hist_{nm}_luo.npy")
            save(s, f"it_hist_bef_{nm}", out)
            save(s, f"it_hist_aft_{nm}", np.maximum(luo - out, 0))
        log(f"time-split counts for {nm} done")


# ----------------------------------------------------------------------------- "after" counts from a matched pool
@nb.njit(parallel=True, cache=True)
def _after_pool(q_item, q_ts, q_user, uniq, first, count, p_ts, p_user, p_et, q_hz, out):
    for r in nb.prange(len(q_item)):
        k = np.searchsorted(uniq, q_item[r])
        if k >= len(uniq) or uniq[k] != q_item[r]:
            continue
        lo = first[k]; hi = lo + count[k]; t = q_ts[r]; u = q_user[r]
        a = lo; b = hi
        while a < b:
            m = (a + b) // 2
            if p_ts[m] <= t:
                a = m + 1
            else:
                b = m
        for j in range(a, hi):
            if p_ts[j] - t > q_hz[r]:
                break
            if u != 0 and p_user[j] == u:
                continue
            out[r, 0] += 1.0
            e = p_et[j]
            if e <= 4:
                out[r, e] += 1.0


def counts_after_pool(thin=55, horizon=96 * 3600):
    """it_hist_aftp_{all,et1..4}: occurrences of the item in history snapshots of OTHER users taken within 96 h AFTER
    the feed. The snapshots come from a pool with the density of val/test in every split: val+test feeds for val/test
    rows; for train rows a random 1/55 of the train feeds (plus val/test). So train rows do not see a denser future
    than test rows do."""
    def hist_rows(split, sel=None):
        f = read_feeds(split); H = f["H"].astype(np.int64)
        d = dict(item=flat(split, "hist_item_id"), ts=np.repeat(f["timestamp"].astype(np.int64), H),
                 user=np.repeat(f["user_id"].astype(np.int64), H), et=flat(split, "hist_event_type"))
        if sel is not None:
            m = np.repeat(sel, H); d = {k: v[m] for k, v in d.items()}
        return d

    def index(parts):
        p = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
        o = np.lexsort((p["ts"], p["item"])); p = {k: np.ascontiguousarray(v[o]) for k, v in p.items()}
        uniq, first, count = np.unique(p["item"], return_index=True, return_counts=True)
        return p, uniq, first.astype(np.int64), count.astype(np.int64)

    ev = [hist_rows("val"), hist_rows("test")]
    f = read_feeds("train")
    thin = int(os.environ.get("POOL_THIN", thin))          # variants for pool diversity: another density / another draw
    sel = np.random.default_rng(int(os.environ.get("POOL_SEED", "7"))).random(len(f["M"])) < 1.0 / thin
    pools = {"eval": index(ev), "train": index(ev + [hist_rows("train", sel)])}
    for s in os.environ.get("POOL_SPLITS", ",".join(SPLITS)).split(","):
        p, uniq, first, count = pools["train" if s == "train" else "eval"]
        f = read_feeds(s); M = f["M"].astype(np.int64)
        out = np.zeros((int(M.sum()), 5), np.float32)
        hz = np.full(len(M), horizon, np.int64)
        if s == "train":      # the same per-feed forward horizons as the trajectory features (src/feats_traj.py)
            import feats_traj
            hz = np.minimum(feats_traj.feed_horizons(len(M), int(os.environ.get("POOL_SEED", "7"))), horizon)
        _after_pool(flat(s, "cand_item_id"), np.repeat(f["timestamp"].astype(np.int64), M),
                    np.repeat(f["user_id"].astype(np.int64), M), uniq, first, count, p["ts"], p["user"], p["et"], np.repeat(hz, M), out)
        for i, nm in enumerate(("all", "et1", "et2", "et3", "et4")):
            save(s, f"it_hist_aftp_{nm}", out[:, i])
        log(f"{s}: aftp_all mean {out[:, 0].mean():.3f}, share >0 {np.mean(out[:, 0] > 0):.3f}")


# ----------------------------------------------------------------------------- recency-aware pool counts (both directions)
@nb.njit(parallel=True, cache=True)
def _pool_recency(q_item, q_ts, q_user, uniq, first, count, p_ts, p_user, p_pos, horizon, out):
    """out columns: 0 after: top-10-position events, 1 after: sum 0.9^pos, 2 before(96h): all, 3 before: top-10,
    4 before: sum 0.9^pos, 5 after within 24h: all."""
    for r in nb.prange(len(q_item)):
        k = np.searchsorted(uniq, q_item[r])
        if k >= len(uniq) or uniq[k] != q_item[r]:
            continue
        lo = first[k]; hi = lo + count[k]; t = q_ts[r]; u = q_user[r]
        a = lo; b = hi
        while a < b:
            m = (a + b) // 2
            if p_ts[m] <= t:
                a = m + 1
            else:
                b = m
        for j in range(a, hi):
            dt = p_ts[j] - t
            if dt > horizon:
                break
            if u != 0 and p_user[j] == u:
                continue
            if p_pos[j] < 10:
                out[r, 0] += 1.0
            out[r, 1] += 0.9 ** p_pos[j]
            if dt <= 86400:
                out[r, 5] += 1.0
        for j in range(a - 1, lo - 1, -1):
            dt = t - p_ts[j]
            if dt > horizon:
                break
            if dt <= 0 or (u != 0 and p_user[j] == u):
                continue
            out[r, 2] += 1.0
            if p_pos[j] < 10:
                out[r, 3] += 1.0
            out[r, 4] += 0.9 ** p_pos[j]


def pool_recency(thin=55, horizon=96 * 3600):
    """rc_aft10, rc_aftw, rc_bef, rc_bef10, rc_befw, rc_aft24: occurrences of the item in OTHER users' history snapshots
    taken within 96 h after / before the feed, with attention to how recent the event is inside that snapshot
    (history position). Pool as in counts_after_pool (val/test density in every split)."""
    def hist_rows(split, sel=None):
        f = read_feeds(split); H = f["H"].astype(np.int64)
        d = dict(item=flat(split, "hist_item_id"), ts=np.repeat(f["timestamp"].astype(np.int64), H),
                 user=np.repeat(f["user_id"].astype(np.int64), H),
                 pos=(np.arange(H.sum()) - np.repeat(np.cumsum(H) - H, H)).astype(np.int64))
        if sel is not None:
            m = np.repeat(sel, H); d = {k: v[m] for k, v in d.items()}
        return d

    def index(parts):
        p = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
        o = np.lexsort((p["ts"], p["item"])); p = {k: np.ascontiguousarray(v[o]) for k, v in p.items()}
        uniq, first, count = np.unique(p["item"], return_index=True, return_counts=True)
        return p, uniq, first.astype(np.int64), count.astype(np.int64)

    only = sys.argv[2:] or list(SPLITS)
    ev = [hist_rows("val"), hist_rows("test")]
    pools = {"eval": index(ev)}
    if "train" in only:
        f = read_feeds("train")
        sel = np.random.default_rng(7).random(len(f["M"])) < 1.0 / thin
        pools["train"] = index(ev + [hist_rows("train", sel)])
    for s in only:
        p, uniq, first, count = pools["train" if s == "train" else "eval"]
        f = read_feeds(s); M = f["M"].astype(np.int64)
        out = np.zeros((int(M.sum()), 6), np.float32)
        _pool_recency(flat(s, "cand_item_id"), np.repeat(f["timestamp"].astype(np.int64), M),
                      np.repeat(f["user_id"].astype(np.int64), M), uniq, first, count, p["ts"], p["user"], p["pos"], horizon, out)
        for i, nm in enumerate(("rc_aft10", "rc_aftw", "rc_bef", "rc_bef10", "rc_befw", "rc_aft24")):
            save(s, nm, out[:, i])
        log(f"{s}: " + " ".join(f"{nm} {out[:, i].mean():.3f}" for i, nm in enumerate(("aft10", "aftw", "bef", "bef10", "befw", "aft24"))))


# ----------------------------------------------------------------------------- exposure
def exposure():
    N = n_items()
    f = read_feeds("train")
    items = flat("train", "cand_item_id")
    day = np.repeat(day_of(f["timestamp"]), f["M"])
    out = np.zeros(len(items), np.float32)
    cum = np.zeros(N, np.int64)
    for d in np.unique(day):
        m = day == d
        out[m] = cum[items[m]]
        cum += np.bincount(items[m], minlength=N)
    save("train", "xp_imp", out)
    for s in ("val", "test"):
        save(s, "xp_imp", cum[flat(s, "cand_item_id")])
    log("exposure done")


# ----------------------------------------------------------------------------- co-visitation
WINDOW, MAX_OCC, DECAY = 20, 3000, 0.95


@nb.njit(parallel=True, cache=True)
def _copy_seqs(sel, hoff, hlen, src, ooff, out):
    for q in nb.prange(len(sel)):
        f = sel[q]
        for j in range(hlen[f]):
            out[ooff[q] + j] = src[hoff[f] + j]


@nb.njit(parallel=True, cache=True)
def _covis(sel, coff, clen, hoff, hlen, fuser, ftime, citem, hitem,
           items, starts, lens, suser, stime, sbefore, uniq, first, count, occ_seq, occ_pos, out):
    for q in nb.prange(len(sel)):
        f = sel[q]
        h = hlen[f]; ho = hoff[f]; user = fuser[f]; tm = ftime[f]
        own = hitem[ho:ho + h].copy()
        order = np.argsort(own, kind="mergesort")       # stable: the newest occurrence of an item comes first
        oi = np.empty(h, np.int32); ow = np.empty(h, np.float64); no = 0
        for jj in range(h):
            j = order[jj]
            if no > 0 and oi[no - 1] == own[j]:
                continue
            oi[no] = own[j]; ow[no] = DECAY ** j; no += 1
        co = coff[f]
        for i in range(clen[f]):
            r = co + i
            c = citem[r]
            k = np.searchsorted(uniq, c)
            if no == 0 or k >= len(uniq) or uniq[k] != c:
                continue
            n = count[k]
            acc = 0.0; scanned = 0.0
            for e in range(first[k] + max(0, n - MAX_OCC), first[k] + n):
                s = occ_seq[e]
                if user != 0 and suser[s] == user:
                    continue
                if sbefore[s] and stime[s] >= tm:
                    continue
                scanned += 1.0
                p = occ_pos[e]; st = starts[s]
                for qq in range(max(0, p - WINDOW), min(lens[s], p + WINDOW + 1)):
                    if qq == p:
                        continue
                    x = items[st + qq]
                    if x == c:
                        continue
                    kk = np.searchsorted(oi[:no], x)
                    if kk < no and oi[kk] == x:
                        acc += ow[kk] / abs(qq - p)
            out[r, 0] = acc; out[r, 1] = scanned; out[r, 2] = acc / np.sqrt(scanned + 1.0)


class SeqIndex:
    """Source sequences (history snapshots as ordered item lists, sorted by time) + inverted index."""

    def __init__(self, parts):
        seqs, lens, users, times, before = [], [], [], [], []
        for split, sel, only_before in parts:
            f = read_feeds(split)
            sel = sel[np.argsort(f["timestamp"][sel], kind="stable")]
            ln = f["H"][sel].astype(np.int64)
            off = np.cumsum(ln) - ln
            buf = np.empty(int(ln.sum()), np.int32)
            _copy_seqs(sel.astype(np.int64), f["hist_off"].astype(np.int64), f["H"].astype(np.int64),
                       flat(split, "hist_item_id"), off, buf)
            seqs.append(buf); lens.append(ln); users.append(f["user_id"][sel].astype(np.int64))
            times.append(f["timestamp"][sel].astype(np.int64)); before.append(np.full(len(sel), only_before))
        self.items = np.concatenate(seqs); self.lens = np.concatenate(lens)
        self.starts = np.cumsum(self.lens) - self.lens
        self.users, self.times, self.before = np.concatenate(users), np.concatenate(times), np.concatenate(before)
        seq = np.repeat(np.arange(len(self.lens), dtype=np.int32), self.lens)
        pos = (np.arange(len(self.items), dtype=np.int64) - np.repeat(self.starts, self.lens)).astype(np.int16)
        order = np.argsort(self.items, kind="stable")
        self.uniq, first, count = np.unique(self.items[order], return_index=True, return_counts=True)
        self.first, self.count = first.astype(np.int64), count.astype(np.int64)
        self.occ_seq, self.occ_pos = seq[order], pos[order]

    def query(self, split, sel, out):
        f = read_feeds(split)
        _covis(np.asarray(sel, np.int64), f["cand_off"].astype(np.int64), f["M"].astype(np.int64),
               f["hist_off"].astype(np.int64), f["H"].astype(np.int64), f["user_id"].astype(np.int64),
               f["timestamp"].astype(np.int64), flat(split, "cand_item_id"), flat(split, "hist_item_id"),
               self.items, self.starts, self.lens, self.users, self.times, self.before,
               self.uniq, self.first, self.count, self.occ_seq, self.occ_pos, out)


def train_sources(before_day=None):
    """Per logged-in user the latest train feed (optionally among days < before_day) + every feed of user 0."""
    f = read_feeds("train")
    idx = np.arange(len(f["user_id"]))
    if before_day is not None:
        idx = idx[day_of(f["timestamp"]) < before_day]
    u, t = f["user_id"][idx], f["timestamp"][idx]
    o = np.lexsort((idx, t, u))
    u_s = u[o]
    last = np.r_[u_s[1:] != u_s[:-1], True] if len(o) else np.zeros(0, bool)
    keep = last | (u_s == 0)
    return np.sort(idx[o][keep])


def covis(only=None):
    names = ("seq_cv_invd20", "seq_cv_pop", "seq_cv_norm")
    if only in (None, "eval"):
        parts = [("train", train_sources(), False)] + [(s, np.arange(len(read_feeds(s)["M"])), True)
                                                        for s in ("val", "test")]
        ix = SeqIndex(parts)
        log(f"eval index: {len(ix.lens):,} sequences, {len(ix.items):,} events")
        for s in ("val", "test"):
            n = int(read_feeds(s)["M"].sum())
            out = np.zeros((n, 3), np.float32)
            ix.query(s, np.arange(len(read_feeds(s)["M"])), out)
            for i, nm in enumerate(names):
                save(s, nm, out[:, i])
            log(f"{s}: mean pop {out[:, 1].mean():.1f}, share known {np.mean(out[:, 1] > 0):.3f}, "
                f"share cv>0 {np.mean(out[:, 0] > 0):.3f}")
        del ix
    if only in (None, "train"):
        f = read_feeds("train")
        day = day_of(f["timestamp"])
        days, cnt = np.unique(day, return_counts=True)
        full = days[cnt > 1000]
        slot = np.searchsorted(full, day, side="right") - 1    # boundary-day feeds join the previous full day
        out = np.zeros((int(f["M"].sum()), 3), np.float32)
        for i, d in enumerate(full):
            sel = np.nonzero(slot == i)[0]
            src = train_sources(before_day=d)
            if len(src) == 0 or len(sel) == 0:
                continue
            ix = SeqIndex([("train", src, False)])
            ix.query("train", sel, out)
            log(f"train day {d}: {len(sel):,} feeds vs {len(ix.lens):,} sequences")
            del ix
        for i, nm in enumerate(names):
            save("train", nm, out[:, i])


if __name__ == "__main__":
    what = sys.argv[1]
    nb.set_num_threads(int(os.environ.get("FEAT_THREADS", "40")))
    if what == "counts":
        counts()
    elif what == "exposure":
        exposure()
    elif what == "pool_recency":
        pool_recency()
    elif what == "counts_after_pool":
        counts_after_pool()
    elif what == "counts_time":
        counts_time()
    elif what == "covis":
        covis(sys.argv[2] if len(sys.argv) > 2 else None)
    log("done")
