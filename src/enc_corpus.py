#!/usr/bin/env python3
"""Corpora and item tables for the self-supervised trajectory encoder (agent D implementation; the design follows
the public hivaze write-up: a causal transformer over history snapshots whose scores become ranker inputs).

A corpus = a set of history snapshots stored oldest -> newest, with two targets per position t:
  tgt_new[t]  item of the first later event whose item has not occurred up to t
  tgt_fe[t]   the same restricted to events of type 1 from source 1 (an item opened from a feed)
Which snapshots enter decides whether the encoder leaks labels (a snapshot taken after a labelled feed of the same
user holds that feed's clicks):
  all   per logged-in user the latest train snapshot + the earliest snapshot over val and test; every user-0 feed.
        Scores val / test rows.
  w1..w3 (blocks of train days: 09-11, 12-16, 17-.. Sep) per logged-in user the latest snapshot BEFORE the block and
        the earliest one INSIDE it; user-0 feeds up to the end of the block. Scores the train rows of the block.
        Train feeds before 09 Sep get no encoder score.

  python src/enc_corpus.py tables            # dense item content table by item id (all splits)
  python src/enc_corpus.py corpus all w1 w2 w3
Output: /root/work/enc/{content.npy, has.npy, <corpus>/{seq_off,item,cat,et,es,tgt_new,tgt_fe,id_slot_items}.npy}
"""
import os, sys, time

import numba as nb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import flat, item_table, read_feeds

OUT = os.environ.get("AVITO_ENC", "/root/work/enc")
SPLITS = ("train", "val", "test")
DAY0 = {"w1": (20705, 20708), "w2": (20708, 20713), "w3": (20713, 10**9)}   # Moscow day numbers [start, end)
MIN_ID_COUNT = 3


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def day_of(ts):
    return (ts.astype(np.int64) + 3 * 3600) // 86400


def n_items():
    return int(max(max(int(flat(s, "cand_item_id", True).max()), int(flat(s, "hist_item_id", True).max()))
                   for s in SPLITS)) + 1


def tables():
    """content[item_id] = int8 content embedding (first split that has one), has[item_id]."""
    N = n_items()
    content = np.zeros((N, 128), np.int8); has = np.zeros(N, np.bool_)
    for s in SPLITS:
        tab = np.asarray(item_table(s))
        for kind in ("cand", "hist"):
            it = flat(s, f"{kind}_item_id"); ei = flat(s, f"{kind}_emb_idx")
            ok = ei >= 0
            u, idx = np.unique(it[ok], return_index=True)
            new = ~has[u]
            content[u[new]] = tab[ei[ok][idx][new]]
            has[u[new]] = True
        log(f"{s}: items with content so far {int(has.sum()):,} of {N:,}")
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/content.npy", content); np.save(f"{OUT}/has.npy", has)


@nb.njit(parallel=True, cache=True)
def _fill(sel_off, sel_len, out_off, h_item, h_cat, h_et, h_es, o_item, o_cat, o_et, o_es, o_new, o_fe):
    """Copy the selected histories reversed (oldest first) and compute the two targets."""
    for q in nb.prange(len(sel_off)):
        L = sel_len[q]; src = sel_off[q]; dst = out_off[q]
        for j in range(L):                       # flat history is newest first
            o_item[dst + j] = h_item[src + L - 1 - j]; o_cat[dst + j] = h_cat[src + L - 1 - j]
            o_et[dst + j] = h_et[src + L - 1 - j]; o_es[dst + j] = h_es[src + L - 1 - j]
        # first occurrence position of every event's item inside the sequence
        first = np.empty(L, np.int64)
        order = np.argsort(o_item[dst:dst + L], kind="mergesort")
        for r in range(L):
            j = order[r]
            if r > 0 and o_item[dst + order[r - 1]] == o_item[dst + j]:
                first[j] = first[order[r - 1]]
            else:
                first[j] = j
        nxt_new = -1; nxt_new_pos = L
        for t in range(L - 1, -1, -1):
            # targets for the state after event t: look at events t+1..L-1
            o_new[dst + t] = -1; o_fe[dst + t] = -1
            for j in range(t + 1, L):
                if first[j] > t:
                    if o_new[dst + t] < 0:
                        o_new[dst + t] = o_item[dst + j]
                    if o_et[dst + j] == 1 and o_es[dst + j] == 1:
                        o_fe[dst + t] = o_item[dst + j]
                        break
                if j - t > 64 and o_new[dst + t] >= 0:      # bounded look-ahead for the feed-open target
                    break


def select(name):
    """(split, feed indices) of the snapshots of a corpus."""
    parts = []
    tr = read_feeds("train"); dtr = day_of(tr["timestamp"]); itr = np.arange(len(dtr))

    def latest(idx, f):
        u, t = f["user_id"][idx], f["timestamp"][idx]
        o = np.lexsort((idx, t, u)); us = u[o]
        last = np.r_[us[1:] != us[:-1], True]
        return idx[o][last & (us != 0)]

    def earliest(idx, f):
        u, t = f["user_id"][idx], f["timestamp"][idx]
        o = np.lexsort((idx, t, u)); us = u[o]
        firstm = np.r_[True, us[1:] != us[:-1]]
        return idx[o][firstm & (us != 0)]

    if name == "all":
        parts.append(("train", np.sort(np.concatenate([latest(itr, tr), itr[tr["user_id"] == 0]]))))
        # earliest snapshot over val and test together
        fv, ft = read_feeds("val"), read_feeds("test")
        u = np.concatenate([fv["user_id"], ft["user_id"]]); t = np.concatenate([fv["timestamp"], ft["timestamp"]])
        sp = np.concatenate([np.zeros(len(fv["user_id"]), np.int8), np.ones(len(ft["user_id"]), np.int8)])
        li = np.concatenate([np.arange(len(fv["user_id"])), np.arange(len(ft["user_id"]))])
        o = np.lexsort((li, t, u)); us = u[o]
        keep = (np.r_[True, us[1:] != us[:-1]] & (us != 0)) | (us == 0)
        parts.append(("val", np.sort(li[o][keep & (sp[o] == 0)]))); parts.append(("test", np.sort(li[o][keep & (sp[o] == 1)])))
    else:
        a, b = DAY0[name]
        before = itr[dtr < a]; inside = itr[(dtr >= a) & (dtr < b)]
        sel = np.concatenate([latest(before, tr), earliest(inside, tr), itr[(tr["user_id"] == 0) & (dtr < b)]])
        parts.append(("train", np.unique(sel)))
    return parts


def corpus(name):
    parts = select(name)
    lens, offs = [], []
    for s, sel in parts:
        f = read_feeds(s); lens.append(f["H"][sel].astype(np.int64)); offs.append(f["hist_off"][sel].astype(np.int64))
    tot = int(sum(l.sum() for l in lens))
    o_item = np.empty(tot, np.int32); o_cat = np.empty(tot, np.int8); o_et = np.empty(tot, np.int8); o_es = np.empty(tot, np.int8)
    o_new = np.empty(tot, np.int32); o_fe = np.empty(tot, np.int32)
    base = 0; seq_len = []
    for (s, sel), L, O in zip(parts, lens, offs):
        out_off = base + np.cumsum(L) - L
        _fill(O, L, out_off, flat(s, "hist_item_id"), flat(s, "hist_category_id"), flat(s, "hist_event_type"),
              flat(s, "hist_event_source"), o_item, o_cat, o_et, o_es, o_new, o_fe)
        base += int(L.sum()); seq_len.append(L)
    seq_len = np.concatenate(seq_len); keep = seq_len > 0
    seq_off = (np.cumsum(seq_len) - seq_len)[keep]; seq_len = seq_len[keep]
    cnt = np.bincount(o_item, minlength=n_items())
    id_items = np.flatnonzero(cnt >= MIN_ID_COUNT).astype(np.int32)        # items that own an ID row (row = index + 1)
    d = f"{OUT}/{name}"; os.makedirs(d, exist_ok=True)
    for k, v in dict(seq_off=seq_off, seq_len=seq_len, item=o_item, cat=o_cat, et=o_et, es=o_es, tgt_new=o_new, tgt_fe=o_fe,
                     id_items=id_items, item_count=cnt.astype(np.int32)).items():
        np.save(f"{d}/{k}.npy", v)
    log(f"corpus {name}: {len(seq_len):,} sequences, {tot:,} events, {len(id_items):,} items with an ID row; "
        f"positions with a feed-open target {np.mean(o_fe >= 0):.3f}, with a new-item target {np.mean(o_new >= 0):.3f}")


if __name__ == "__main__":
    nb.set_num_threads(int(os.environ.get("FEAT_THREADS", "40")))
    if sys.argv[1] == "tables":
        tables()
    else:
        for c in sys.argv[2:]:
            corpus(c)
    log("done")
