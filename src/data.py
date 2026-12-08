"""Splits on the GPU and padded batches cut from them (agent D).

A split = flat arrays from ``src/flatten.py`` + this split's item-embedding table + optional
pre-computed per-candidate inputs (``<feat_dir>/<split>/<name>.npy``, float32).
Everything lives on the GPU except (optionally) the big ``inputs`` matrix of train, which can stay
in host memory (``host_inputs=True``) so that a 32 GB card is enough.
"""
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch

FLAT = os.environ.get("AVITO_FLAT", "/root/work/flat")
DATA = os.environ.get("AVITO_DATA", "/data/competition")
FEAT = os.environ.get("AVITO_FEAT", "/root/work/feat")
SIZE_STEP, HIST_STEP, MAX_HIST = 16, 64, 256


def read_feeds(split):
    t = pq.read_table(f"{FLAT}/{split}/feeds.parquet")
    return {c: t[c].to_numpy() for c in t.column_names}


def flat(split, name, mmap=False):
    return np.load(f"{FLAT}/{split}/{name}.npy", mmap_mode="r" if mmap else None)


def has_flat(split, name):
    return os.path.exists(f"{FLAT}/{split}/{name}.npy")


def item_table(split):
    d = f"{DATA}/{split}/item_embeddings"
    meta = json.load(open(f"{d}/data.meta"))
    return np.memmap(f"{d}/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def feat(split, name, mmap=False):
    return np.load(f"{FEAT}/{split}/{name}.npy", mmap_mode="r" if mmap else None)


def scale_input(x, how, spec=None):
    """Fixed, split-independent transform of a stored input. NaN -> 0."""
    if how == "presence":
        return (~np.isnan(x)).astype(np.float32)
    x = x.astype(np.float32)
    if how == "aff":        # z1: (x - mu) / sd with train statistics written in the recipe, +-8; NaN -> 0 = the train mean
        if spec.get("log"):     # count-like column: log1p first (the statistics are those of the transformed column)
            x = np.log1p(np.maximum(x, 0))
        x = np.clip((x - np.float32(spec["mu"])) / np.float32(spec["sd"]), -8, 8)
    elif how == "log":
        x = np.log1p(np.maximum(x, 0))
    elif how == "log50":
        x = np.log1p(np.clip(x, 0, 50))
    elif how == "clip5":
        x = np.clip(x, -5, 5)
    else:
        x = np.clip(x, -10, 10)
    return np.nan_to_num(x, nan=0.0)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-3)


def plan_batches(sizes, feed_ids, max_cands=32768, max_feeds=512, rng=None):
    """Batches of feeds of the same padded size (multiple of 16). rng -> shuffled."""
    feed_ids = np.asarray(feed_ids)
    padded = (sizes[feed_ids] + SIZE_STEP - 1) // SIZE_STEP * SIZE_STEP
    out = []
    for m in np.unique(padded):
        b = feed_ids[padded == m]
        if rng is not None:
            b = rng.permutation(b)
        per = int(max(1, min(max_feeds, max_cands // m)))
        out += [b[i:i + per] for i in range(0, len(b), per)]
    if rng is not None:
        out = [out[k] for k in rng.permutation(len(out))]
    return out


def shared_matrix(shape, path=None):
    """z1: a float16 [n, k] host tensor in an anonymous memory file, so that several processes read ONE copy of the train
    inputs (two private copies of a 100-column matrix are 100 GiB).  Without ``path`` the file is created (memfd: no size limit of
    /dev/shm, freed when the last process exits) and (tensor, path) is returned; other processes of the same user map it by that
    path while the creator is alive.  A CPU tensor must not be sent to a child inside a pickled object: torch would copy it."""
    import mmap
    nbytes = int(shape[0]) * int(shape[1]) * 2
    if path is None:
        fd = os.memfd_create("train_inputs"); os.ftruncate(fd, nbytes); path = f"/proc/{os.getpid()}/fd/{fd}"
        mm = mmap.mmap(fd, nbytes)          # the descriptor stays open: the path refers to it
    else:
        fd = os.open(path, os.O_RDWR); mm = mmap.mmap(fd, nbytes); os.close(fd)
    return torch.from_numpy(np.frombuffer(mm, dtype=np.float16).reshape(shape)), path


class Split:
    def __init__(self, name, inputs=(), device="cuda", host_inputs=False, max_hist=MAX_HIST):
        """inputs: list of dicts {name, scale} — the pre-computed inputs to attach (column order kept)."""
        self.name, self.device, self.max_hist = name, torch.device(device), max_hist
        dev = self.device
        f = read_feeds(name)
        self.sizes = f["M"].astype(np.int64)
        self.hlens = f["H"].astype(np.int64)
        self.cand_off = f["cand_off"].astype(np.int64)
        self.user_ids = f["user_id"]
        self.timestamp = f["timestamp"]
        self.feed_id = f["feed_id"]
        self.n_feeds, self.n_cands, self.n_hist = len(self.sizes), int(self.sizes.sum()), int(self.hlens.sum())
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        self.t_size, self.t_hlen = T(self.sizes), T(self.hlens)
        self.t_coff, self.t_hoff = T(self.cand_off), T(f["hist_off"].astype(np.int64))
        self.t_uemb = T(flat(name, "user_emb"))
        self.t_anon = T(self.user_ids == 0)
        self.c_emb = T(flat(name, "cand_emb_idx"))
        self.c_cat = T(flat(name, "cand_category_id"))
        # f1..f5 lie in [0, 1]: stored as 16-bit fixed point (error < 8e-6) to save 2.5 GB of GPU memory
        self.c_num = torch.stack([T(np.round(flat(name, f"cand_f{k}").astype(np.float64) * 65534 - 32767)
                                    .astype(np.int16)) for k in range(1, 6)], 1)
        self.targets = flat(name, "cand_target").astype(np.float32) if has_flat(name, "cand_target") else None
        self.c_tgt = None if self.targets is None else T(self.targets.astype(np.int8))
        self.c_pos = T(flat(name, "cand_pos")) if has_flat(name, "cand_pos") else None
        self.h_emb = T(flat(name, "hist_emb_idx"))
        self.h_cat = T(flat(name, "hist_category_id"))
        self.h_type = T(flat(name, "hist_event_type"))
        self.h_src = T(flat(name, "hist_event_source"))
        self.items = T(np.array(item_table(name)))
        self.inputs = None
        self.attach_inputs(inputs, host_inputs)
        self.dmix = None      # [n_feeds, 3] domain mix (train)
        self.extras = None    # [n_cands, n_extras] fine-tune-only inputs (val/test)
        self.teacher = None   # [n_cands] teacher logits (train)

    def attach_inputs(self, inputs, host=False, shared=None):
        """Load the pre-computed inputs (float16 [n_cands, n_inputs]) onto the GPU or, with host=True, into RAM.
        z1: shared = path of a matrix that another process has already filled (see shared_matrix) -> it is only mapped."""
        self.input_spec = list(inputs)
        if not inputs:
            return
        if shared:
            self.inputs = shared_matrix((self.n_cands, len(inputs)), shared)[0]
            return
        idev = torch.device("cpu") if host else self.device
        self.inputs = torch.empty((self.n_cands, len(inputs)), dtype=torch.float16, device=idev)
        self.fill_inputs(self.inputs, inputs)

    def fill_inputs(self, out, inputs):
        def one(k):      # z1: columns are read and scaled by a few threads (numpy and torch release the GIL here): 7 min -> ~1.5 min
            spec = inputs[k]
            col = torch.from_numpy(scale_input(feat(self.name, spec["name"]), spec.get("scale", "clip10"), spec))
            out[:, k] = col.to(out.device, torch.float16)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(int(os.environ.get("LOAD_THREADS", "6"))) as ex:
            list(ex.map(one, range(len(inputs))))

    def set_extras(self, specs, stats=None):
        """Fine-tune-only inputs: log1p for count-like columns, standardise, clip to +-6. Returns stats."""
        v = np.stack([feat(self.name, s).astype(np.float32) for s in specs], 1)
        logc = stats["logc"] if stats else (np.nanmin(v, 0) >= 0) & (np.nanmax(v, 0) > 20)
        v[:, logc] = np.log1p(np.maximum(v[:, logc], 0))
        if stats is None:
            stats = dict(logc=logc, mean=np.nanmean(v, 0), std=np.nanstd(v, 0) + 1e-6)
        v = np.nan_to_num(np.clip((v - stats["mean"]) / stats["std"], -6, 6), nan=0.0)
        self.extras = torch.from_numpy(v.astype(np.float32)).to(self.device)
        return stats

    def plan(self, feed_ids=None, max_cands=32768, max_feeds=512, rng=None):
        if feed_ids is None:
            feed_ids = np.arange(self.n_feeds)
        return plan_batches(self.sizes, feed_ids, max_cands, max_feeds, rng)

    @torch.no_grad()
    def gather(self, feed_ids, with_pos=False):
        dev = self.device
        feed_ids = np.asarray(feed_ids)
        fi = torch.from_numpy(feed_ids.astype(np.int64)).to(dev)
        size = self.t_size[fi]
        W = int(-(-self.sizes[feed_ids].max() // SIZE_STEP) * SIZE_STEP)
        slot = torch.arange(W, device=dev)
        cmask = slot[None] < size[:, None]
        first = self.t_coff[fi][:, None]
        row = torch.where(cmask, first + slot[None], first)
        er = self.c_emb[row]
        noemb = er < 0
        cemb = self.items[er.clamp_min(0).long()].float()
        cemb[noemb] = 0.0

        hl = self.t_hlen[fi].clamp_max(self.max_hist)
        K = int(np.minimum(self.hlens[feed_ids], self.max_hist).max())
        K = min(max(-(-K // HIST_STEP) * HIST_STEP, HIST_STEP), self.max_hist)
        hslot = torch.arange(K, device=dev)
        hmask = hslot[None] < hl[:, None]
        hfirst = self.t_hoff[fi][:, None]
        ev = torch.where(hmask, hfirst + hslot[None], hfirst).clamp_max(self.n_hist - 1)
        hr = self.h_emb[ev]
        hmiss = (hr < 0) | ~hmask
        hemb = self.items[hr.clamp_min(0).long()].float()
        hemb[hmiss] = 0.0
        uemb = self.t_uemb[fi].float()
        b = dict(feed=fi, size=size, hlen=hl, anon=self.t_anon[fi], cmask=cmask, crow=row,
                 cemb=cemb, cunit=unit(cemb), cnoemb=noemb, ccat=self.c_cat[row].long(), cnum=(self.c_num[row].float() + 32767.0) / 65534.0,
                 hmask=hmask, hunit=unit(hemb), hhas=~hmiss, hcat=self.h_cat[ev].long(),
                 htype=self.h_type[ev].long(), hsrc=self.h_src[ev].long(), uemb=uemb, uunit=unit(uemb),
                 inputs=None, target=None, pos=None, dmix=None, extras=None, teacher=None)
        rc = None
        if self.inputs is not None:
            if self.inputs.device == dev:
                b["inputs"] = self.inputs[row].float()
            else:
                rc = row.cpu(); b["inputs"] = self.inputs[rc].to(dev, non_blocking=True).float()
        if self.c_tgt is not None:
            b["target"] = self.c_tgt[row].float() * cmask
        if self.dmix is not None:
            b["dmix"] = self.dmix[fi]
        if self.extras is not None:
            b["extras"] = self.extras[row]
        if self.teacher is not None:
            if self.teacher.device == dev:
                b["teacher"] = self.teacher[row]
            else:      # z1: host copy shared by the jobs of a card (0.5 GiB of GPU memory less)
                b["teacher"] = self.teacher[row.cpu() if rc is None else rc].to(dev, non_blocking=True)
        if with_pos and self.c_pos is not None:
            b["pos"] = self.c_pos[row].long()
        return b


def ndcg_per_feed(scores, targets, sizes):
    """Competition NDCG per feed (binary gains, full list, pessimistic ties, no-click feed = 1)."""
    scores = np.asarray(scores, np.float64); targets = np.asarray(targets, np.float64)
    sizes = np.asarray(sizes); n = len(sizes)
    off = np.cumsum(sizes) - sizes
    fid = np.repeat(np.arange(n), sizes)
    order = np.lexsort((targets, -scores, fid))
    st = targets[order]
    pos = np.arange(len(order)) - np.repeat(off, sizes)
    disc = 1.0 / np.log2(pos + 2.0)
    dcg = np.bincount(fid, weights=st * disc, minlength=n)
    npos = np.bincount(fid, weights=targets, minlength=n)
    idcg = np.bincount(fid, weights=(pos < np.repeat(npos, sizes)) * disc, minlength=n)
    out = np.ones(n)
    ok = idcg > 0
    out[ok] = dcg[ok] / idcg[ok]
    return out


def ndcg(scores, targets, sizes):
    return float(ndcg_per_feed(scores, targets, sizes).mean())
