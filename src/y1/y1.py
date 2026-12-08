#!/usr/bin/env python3
"""y1 stage-1 model: listwise set-transformer over (candidates x history), agent y1.

Data: flat arrays (kit) + /root/work/prep/<split>/xc.npy (prep.py).  Everything that depends on the history or on the
other candidates of the feed is computed on the GPU inside the batch (feats()).
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/kit")
import kit

PREP = "/root/work/prep"
WORK = "/root/work"
NCAT, NTYPE, NSRC = 130, 12, 64


# ------------------------------------------------------------------ data
class Split:
    def __init__(s, name):
        s.name = name
        f = kit.read_feeds(name)
        s.M = f["M"].astype(np.int64); s.H = f["H"].astype(np.int64)
        s.coff = f["cand_off"].astype(np.int64); s.hoff = f["hist_off"].astype(np.int64)
        s.ts = f["timestamp"].astype(np.int64); s.uid = f["user_id"].astype(np.int64)
        s.day = (s.ts + 3 * 3600) // 86400
        s.n = len(s.M)
        s.xc = np.load(f"{PREP}/{name}/xc.npy", mmap_mode="r")
        s.cols = json.load(open(f"{PREP}/columns.json"))
        mm = lambda k: kit.flat(name, k, mmap=True)
        s.cat = mm("cand_category_id"); s.eidx = mm("cand_emb_idx")
        s.y = mm("cand_target") if os.path.exists(f"{kit.FLAT}/{name}/cand_target.npy") else None
        s.hcat = mm("hist_category_id"); s.htype = mm("hist_event_type"); s.hsrc = mm("hist_event_source"); s.heidx = mm("hist_emb_idx")
        s.uemb = mm("user_emb")
        s.table = kit.item_table(name)
        s.teacher = np.load(f"{WORK}/teachers/t_v2.npy", mmap_mode="r") if name == "train" else None
        if name == "train" and os.path.exists(f"{WORK}/p_random.npy"):
            s.prand = np.load(f"{WORK}/p_random.npy").astype(np.float32)
        else:
            s.prand = np.ones(s.n, np.float32)
        s.extra = None      # optional [N, k] float16 extra candidate columns (stage 2)
        s.pos = mm("cand_pos") if os.path.exists(f"{kit.FLAT}/{name}/cand_pos.npy") else None
        s.cutK = None       # per-feed prefix length of the truncated copies (stage: synthetic short random feeds)
        s.hx = None         # optional [n_events, k] float16 extra history-event columns (stage 2)


def _ragged(off, ln):
    """Flat source indices + (row, col) of a padded batch for segments off[i] .. off[i]+ln[i]."""
    tot = int(ln.sum()); start = np.cumsum(ln) - ln
    rows = np.repeat(np.arange(len(ln)), ln); cols = np.arange(tot) - np.repeat(start, ln)
    return np.repeat(off, ln) + cols, rows, cols


def make_batch(sp, ids, hcap, use_cols=None):
    ids = np.asarray(ids); virt = ids >= sp.n          # id >= n: a truncated copy of feed id - n (its first cutK shown candidates)
    ids = np.where(virt, ids - sp.n, ids)
    M = sp.M[ids]; B = len(ids)
    src, r, c = _ragged(sp.coff[ids], M)
    if virt.any():
        keep = ~virt[r] | (np.asarray(sp.pos[src]) < sp.cutK[ids][r])
        src, r = src[keep], r[keep]; M = np.bincount(r, minlength=B).astype(np.int64); c = np.arange(len(src)) - (np.cumsum(M) - M)[r]
    Mm = int(M.max())
    xs = np.asarray(sp.xc[src])
    if use_cols is not None:
        xs = xs[:, use_cols]
    if sp.extra is not None:
        xs = np.concatenate([xs, np.asarray(sp.extra[src])], 1)
    x = np.zeros((B, Mm, xs.shape[1]), np.float16); x[r, c] = xs
    ei = np.asarray(sp.eidx[src]).astype(np.int64)
    cemb = np.zeros((B, Mm, 128), np.int8); cemb[r, c] = sp.table[np.maximum(ei, 0)]
    cno = np.zeros((B, Mm), np.bool_); cno[r, c] = ei < 0
    ccat = np.zeros((B, Mm), np.int16); ccat[r, c] = np.asarray(sp.cat[src]).astype(np.int16) + 1
    out = dict(x=x, cemb=cemb, cno=cno, ccat=ccat, M=M.astype(np.int32))
    if sp.y is not None:
        y = np.zeros((B, Mm), np.float32); y[r, c] = sp.y[src]; out["y"] = y
    if sp.teacher is not None:
        t = np.zeros((B, Mm), np.float32); t[r, c] = sp.teacher[src]; out["t"] = t
    if getattr(sp, "use_pos", False) and sp.pos is not None:      # shown position, train only (position-bias tower of the click loss)
        ps = np.zeros((B, Mm), np.int16); ps[r, c] = np.clip(np.asarray(sp.pos[src]), 0, 300); out["pos"] = ps
    H = np.minimum(sp.H[ids], hcap)
    hs, hr, hc = _ragged(sp.hoff[ids], H)
    Hfull = sp.H[ids]
    vcap = getattr(sp, "vcap", 0)
    if vcap:        # history mode alignment: keep only the `vcap` newest view events (val/test are collected with a ~100-view ceiling)
        is1 = np.asarray(sp.htype[hs]) == 1; cs = np.cumsum(is1); st = np.cumsum(H) - H
        rank = cs - np.concatenate([[0], cs])[st][hr]
        keep = ~is1 | (rank <= vcap)
        hs, hr = hs[keep], hr[keep]; Hn = np.bincount(hr, minlength=B).astype(H.dtype)
        Hfull = Hfull - (H - Hn); H = Hn; hc = np.arange(len(hs)) - (np.cumsum(H) - H)[hr]
    Hm = max(int(H.max()), 1)
    hi = np.asarray(sp.heidx[hs]).astype(np.int64)
    hemb = np.zeros((B, Hm, 128), np.int8); hemb[hr, hc] = sp.table[np.maximum(hi, 0)]
    hno = np.zeros((B, Hm), np.bool_); hno[hr, hc] = hi < 0
    hcat = np.zeros((B, Hm), np.int16); hcat[hr, hc] = np.asarray(sp.hcat[hs]).astype(np.int16) + 1
    htype = np.zeros((B, Hm), np.int16); htype[hr, hc] = sp.htype[hs]
    hsrc = np.zeros((B, Hm), np.int16); hsrc[hr, hc] = sp.hsrc[hs]
    if sp.hx is not None:
        hx = np.zeros((B, Hm, sp.hx.shape[1]), np.float16); hx[hr, hc] = sp.hx[hs]; out["hx"] = hx
    out.update(hemb=hemb, hno=hno, hcat=hcat, htype=htype, hsrc=hsrc, H=H.astype(np.int32),
               Hfull=Hfull.astype(np.int32), uemb=np.asarray(sp.uemb[np.sort(ids)])[np.argsort(np.argsort(ids))],
               anon=(sp.uid[ids] == 0), dom=(sp.prand[ids] > 0.5))
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}


class BatchDS(torch.utils.data.Dataset):
    def __init__(s, sp, batches, hcap, use_cols=None):
        s.sp, s.batches, s.hcap, s.use_cols = sp, batches, hcap, use_cols

    def __len__(s):
        return len(s.batches)

    def __getitem__(s, i):
        return make_batch(s.sp, s.batches[i], s.hcap, s.use_cols)


def loader(sp, batches, hcap, workers=12, use_cols=None):
    return torch.utils.data.DataLoader(BatchDS(sp, batches, hcap, use_cols), batch_size=None, shuffle=False, num_workers=workers,
                                       prefetch_factor=4 if workers else None, multiprocessing_context="fork" if workers else None,
                                       pin_memory=True)


def train_batches(sp, ids, bs, rng, chunk=64, mcap=0):
    """Shuffle, sort by M inside chunks of `chunk` batches (little padding), shuffle the batches.
    mcap > 0: a batch is cut so that B * Mmax^2 <= bs * mcap^2 (memory of the candidate self-attention)."""
    ids = rng.permutation(ids); out = []
    Mof = (lambda v: np.where(v >= sp.n, sp.cutK[v % sp.n], sp.M[v % sp.n])) if getattr(sp, "cutK", None) is not None else (lambda v: sp.M[v])
    for a in range(0, len(ids), bs * chunk):
        blk = ids[a:a + bs * chunk]; blk = blk[np.argsort(Mof(blk), kind="stable")]
        if mcap <= 0:
            out += [blk[i:i + bs] for i in range(0, len(blk), bs)]
            continue
        i = 0
        while i < len(blk):
            j = min(i + bs, len(blk))
            while j - i > 16 and (j - i) * int(Mof(blk[j - 1:j])[0]) ** 2 > bs * mcap * mcap:
                j = i + max(16, int((j - i) * 0.8))
            out.append(blk[i:j]); i = j
    perm = rng.permutation(len(out))
    return [out[i] for i in perm]


def sample_trunc(sp, src_ids, rng, kmax=50, reps=2):
    """Synthetic short random-order feeds: for a long random-order feed draw a prefix length K ~ U[2, kmax] and keep the copy if at
    least one click falls among its first K shown candidates (a real feed always has a click).  Returns virtual ids (id + n)."""
    if sp.cutK is None:
        sp.cutK = np.zeros(sp.n, np.int32)
    src, r, _ = _ragged(sp.coff[src_ids], sp.M[src_ids]); y = np.asarray(sp.y[src]) > 0
    pc = np.where(y, np.asarray(sp.pos[src]).astype(np.int64), 10 ** 6)
    first = np.full(len(src_ids), 10 ** 6, np.int64); np.minimum.at(first, r, pc)       # position of the earliest click
    best = np.zeros(len(src_ids), np.int64)
    for _ in range(reps):
        K = rng.integers(2, kmax + 1, len(src_ids)); ok = (first < K) & (K < sp.M[src_ids]) & (best == 0); best = np.where(ok, K, best)
    sel = best > 0; sp.cutK[src_ids[sel]] = best[sel]
    return src_ids[sel] + sp.n


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


# ------------------------------------------------------------------ in-batch features
def infeed(X, cmask):
    """z-score and tie-aware percentile rank of every column inside the feed.  X [B, M, F]."""
    m = cmask[:, :, None].float(); n = m.sum(1, keepdim=True).clamp(min=1)
    mean = (X * m).sum(1, keepdim=True) / n
    var = (((X - mean) ** 2) * m).sum(1, keepdim=True) / n
    z = ((X - mean) / (var + 1e-4).sqrt()).clamp(-5, 5)
    Xs = X.masked_fill(~cmask[:, :, None], float("inf")).transpose(1, 2).contiguous()
    srt = Xs.sort(-1).values
    lo = torch.searchsorted(srt, Xs, right=False); hi = torch.searchsorted(srt, Xs, right=True)
    rank = ((lo + hi).float() * 0.5 / n.transpose(1, 2) - 0.5).clamp(-0.5, 0.5).transpose(1, 2)
    return z * m, rank * m


@torch.no_grad()
def feats(b, cfg):
    """Returns the candidate input matrix and the similarity tensors used as attention biases."""
    Mv = b["M"].long(); Hv = b["H"].long()
    B, Mm = b["ccat"].shape; Hm = b["hcat"].shape[1]; dev = Mv.device
    cmask = torch.arange(Mm, device=dev)[None] < Mv[:, None]
    hmask = torch.arange(Hm, device=dev)[None] < Hv[:, None]
    ce = b["cemb"].float(); he = b["hemb"].float(); ue = b["uemb"].float()
    cnorm = ce.norm(dim=-1); cn = ce / cnorm.clamp(min=1)[..., None]
    hn = F.normalize(he, dim=-1, eps=1.0); un = F.normalize(ue, dim=-1, eps=1.0)
    sim = cn @ hn.transpose(1, 2)                                   # [B, M, H]
    NEG = -2.0
    hm3 = hmask[:, None, :]
    simm = sim.masked_fill(~hm3, NEG)
    hasH = (Hv > 0).float()[:, None]
    fs = []
    fs.append(simm.max(-1).values)
    fs.append(simm[:, :, :8].max(-1).values)
    fs.append(simm[:, :, :32].max(-1).values)
    fs.append((sim * hm3).sum(-1) / Hv.clamp(min=1)[:, None])
    w = torch.softmax(simm * 10.0 + (~hm3) * -1e4, -1)
    fs.append((w * sim).sum(-1))
    k = min(3, Hm)
    fs.append(simm.topk(k, -1).values.clamp(min=NEG).mean(-1))
    ht = b["htype"].long()
    tcnt = []
    eq = (b["ccat"][:, :, None] == b["hcat"][:, None, :]) & hm3      # same category  [B, M, H]
    eqf = eq.float()
    for t in range(1, 11):
        mt = (ht == t) & hmask
        fs.append(simm.masked_fill(~mt[:, None, :], NEG).max(-1).values)
        tcnt.append((eqf * mt[:, None, :]).sum(-1))
    fs = [f.clamp(min=-1) * hasH for f in fs]
    cu = (cn * un[:, None, :]).sum(-1)
    fs += [cu, (ce * ue[:, None, :]).sum(-1) / 16129.0 / 8, cnorm / 127.0 / 8, b["cno"].float()]
    cnt = eqf.sum(-1); Hc = Hv.clamp(min=1)[:, None].float()
    fs += [torch.log1p(cnt), cnt / Hc]
    for t in range(4):
        fs += [torch.log1p(tcnt[t]), tcnt[t] / Hc]
    for t in range(4, 10):
        fs.append(torch.log1p(tcnt[t]))
    first = torch.where(eq.any(-1), eq.float().argmax(-1).float(), torch.full_like(cnt, 1e6))
    fs.append(1.0 / (1.0 + first))
    # feed composition
    oh = F.one_hot(b["ccat"].long(), NCAT).float() * cmask[..., None]
    ccount = oh.sum(1)                                              # [B, NCAT]
    same = torch.gather(ccount, 1, b["ccat"].long())
    Mf = Mv.float()[:, None]
    fs += [same / Mf, torch.log(Mf).expand(B, Mm) / 5, torch.log1p(b["Hfull"].float())[:, None].expand(B, Mm) / 5,
           b["anon"].float()[:, None].expand(B, Mm), (ccount > 0).float().sum(1, keepdim=True).expand(B, Mm) / 20]
    # candidate neighbourhood
    scc = cn @ cn.transpose(1, 2)
    eye = torch.eye(Mm, device=dev, dtype=torch.bool)[None]
    sccm = scc.masked_fill(~cmask[:, None, :] | eye, NEG)
    fs.append(sccm.max(-1).values)
    fs.append((scc * (cmask[:, None, :] & ~eye)).sum(-1) / (Mf - 1).clamp(min=1))
    fs.append(sccm.topk(min(5, Mm), -1).values.clamp(min=NEG).mean(-1))
    # competition of candidates for history events
    rec = (0.97 ** torch.arange(Hm, device=dev).float())[None] * hmask
    recn = rec / rec.sum(-1, keepdim=True).clamp(min=1e-6)
    for tau in (10.0, 40.0):
        p = torch.softmax(sim * tau + (~cmask[:, :, None]) * -1e4, 1)
        fs.append((p * recn[:, None, :]).sum(-1) * Mf / 5)
        fs.append((p * hm3).sum(-1) / Hc * Mf / 5)
    if getattr(cfg, "knrm", 0):        # kernel counts: HOW MANY history events are similar to the candidate (attention cannot count)
        hv_ = (hmask & ~b["hno"])[:, None, :]
        for thr in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            hit = ((sim > thr) & hv_).float()
            fs += [torch.log1p(hit.sum(-1)), torch.log1p(hit[:, :, :32].sum(-1))]
            if thr in (0.5, 0.7):
                for grp in (ht == 1, (ht >= 2) & (ht <= 4), ht >= 5):
                    fs.append(torch.log1p((hit * grp[:, None, :]).sum(-1)))
        for tau in (5.0, 10.0, 20.0):
            fs.append(torch.logsumexp((sim * tau).masked_fill(~hv_, -1e4), -1).clamp(min=-20) / tau * hasH)
        fs.append(((sim - 0.3).clamp(min=0) * hv_).sum(-1) / 5)
    if getattr(cfg, "comp2", 0):       # competition of candidates for history events, normalised over the candidates of every event
        hv = hmask & ~b["hno"]; hv3 = hv[:, None, :]; cm3 = cmask[:, :, None]
        nhv = hv.sum(-1).clamp(min=1).float()[:, None]; hasV = (hv.sum(-1) > 0).float()[:, None]
        def wn(dec):
            w_ = (dec ** torch.arange(Hm, device=dev).float())[None] * hv
            return (w_ / w_.sum(-1, keepdim=True).clamp(min=1e-6))[:, None, :]
        w97, w90 = wn(0.97), wn(0.90)
        def first(t, k):       # mean over the first k valid-embedding events
            m_ = hv3[:, :, :k].float(); return (t[:, :, :k] * m_).sum(-1) / m_.sum(-1).clamp(min=1)
        simc = sim.masked_fill(~cm3, NEG)
        top2 = simc.topk(2, dim=1).values
        top1 = ((simc >= top2[:, 0:1, :] - 1e-6) & cm3 & hv3).float()
        fs += [top1.sum(-1) / nhv, (top1 * w97).sum(-1), (top1 * w90).sum(-1), first(top1, 8)]
        order = simc.argsort(1, descending=True)
        rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(Mm, device=dev)[None, :, None].expand_as(order))
        rr = 1.0 / (1.0 + rank.float())
        fs += [(rr * hv3).sum(-1) / nhv, (rr * w97).sum(-1), first(rr, 8)]
        other = torch.where(top1 > 0, top2[:, 1:2, :].expand_as(sim), top2[:, 0:1, :].expand_as(sim))
        margin = sim - other
        fs += [margin.masked_fill(~hv3, NEG).max(-1).values.clamp(min=-1) * hasV, (margin.clamp(min=0) * w97).sum(-1) * 5]
        mean_c = (sim * cm3).sum(1, keepdim=True) / Mf[:, :, None]
        var_c = (((sim - mean_c) ** 2) * cm3).sum(1, keepdim=True) / Mf[:, :, None]
        zc = ((sim - mean_c) / (var_c + 1e-4).sqrt()).clamp(-6, 6)
        fs += [zc.masked_fill(~hv3, -10.0).max(-1).values.clamp(min=-5) * hasV / 3, (zc * w97).sum(-1), (zc * w90).sum(-1), first(zc, 8), first(zc, 32), (zc * hv3).sum(-1) / nhv]
        for grp in (ht == 1, (ht >= 2) & (ht <= 4), ht >= 5):
            g_ = (grp & hv)
            fs.append(zc.masked_fill(~g_[:, None, :], -10.0).max(-1).values.clamp(min=-5) * (g_.sum(-1) > 0).float()[:, None] / 3)
    dyn = torch.stack(fs, -1)
    dyn = torch.nan_to_num(dyn, nan=0.0, posinf=0.0, neginf=0.0)
    X = torch.cat([b["x"].float(), dyn], -1) * cmask[..., None]
    z, rk = infeed(X, cmask)
    Xall = torch.cat([X, z, rk], -1)
    # attention inputs: user token is key 0 of the memory
    sim_ext = torch.cat([cu[:, :, None], sim], -1)
    eq_ext = torch.cat([torch.zeros_like(cu[:, :, None]), eqf], -1)
    hmask_ext = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), hmask], 1)
    return dict(X=Xall, cmask=cmask, hmask=hmask_ext, sim=sim_ext, eq=eq_ext, scc=scc, cn=cn, hn=hn, un=un)


N_DYN = 6 + 10 + 4 + 2 + 8 + 6 + 1 + 5 + 3 + 4
N_COMP2 = 4 + 3 + 2 + 6 + 3


N_KNRM = 12 + 6 + 3 + 1


def n_dyn(cfg):
    return N_DYN + (N_COMP2 if getattr(cfg, "comp2", 0) else 0) + (N_KNRM if getattr(cfg, "knrm", 0) else 0)


# ------------------------------------------------------------------ model
class Attn(nn.Module):
    """Pre-norm attention with an additive bias on the logits."""

    def __init__(s, d, nh, drop):
        super().__init__()
        s.nh = nh; s.nq = nn.LayerNorm(d); s.q = nn.Linear(d, d); s.k = nn.Linear(d, d); s.v = nn.Linear(d, d); s.o = nn.Linear(d, d)
        s.drop = nn.Dropout(drop)

    def forward(s, x, mem, bias):
        B, M, d = x.shape; K = mem.shape[1]; nh = s.nh
        q = s.q(s.nq(x)).view(B, M, nh, d // nh).transpose(1, 2)
        k = s.k(mem).view(B, K, nh, d // nh).transpose(1, 2)
        v = s.v(mem).view(B, K, nh, d // nh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return x + s.drop(s.o(o.transpose(1, 2).reshape(B, M, d)))


class FFN(nn.Module):
    def __init__(s, d, mult, drop):
        super().__init__()
        s.n = nn.LayerNorm(d); s.a = nn.Linear(d, d * mult); s.b = nn.Linear(d * mult, d); s.drop = nn.Dropout(drop)

    def forward(s, x):
        return x + s.drop(s.b(F.gelu(s.a(s.n(x)))))


class Layer(nn.Module):
    def __init__(s, d, nh, drop, cfg):
        super().__init__()
        s.cfg = cfg
        if cfg.xattn:
            s.x = Attn(d, nh, drop); s.nm = nn.LayerNorm(d)
            s.a_sim = nn.Parameter(torch.linspace(0, cfg.sim_init, nh)); s.a_eq = nn.Parameter(torch.zeros(nh))
        if cfg.sattn:
            s.s = Attn(d, nh, drop); s.ns = nn.LayerNorm(d)
            s.a_cc = nn.Parameter(torch.linspace(0, cfg.sim_init / 2, nh))
        if getattr(cfg, "h2c", 0):      # history events attend to the candidates (softmax over candidates = competition)
            s.h = Attn(d, nh, drop); s.nc = nn.LayerNorm(d); s.fh = FFN(d, 2, drop)
            s.a_hc = nn.Parameter(torch.linspace(0, cfg.sim_init * 2, nh))
        s.f = FFN(d, 4, drop)

    def forward(s, x, mem, f, hpad, cpad):
        dt = x.dtype
        if getattr(s.cfg, "h2c", 0) and s.cfg.xattn:
            bias = torch.addcmul(cpad, s.a_hc.to(dt)[None, :, None, None], f["sim_h"].transpose(-1, -2))
            mem = s.fh(s.h(mem, s.nc(x), bias))
        if s.cfg.xattn:
            bias = torch.addcmul(hpad, s.a_sim.to(dt)[None, :, None, None], f["sim_h"])
            bias = torch.addcmul(bias, s.a_eq.to(dt)[None, :, None, None], f["eq_h"])
            x = s.x(x, s.nm(mem), bias)
        if s.cfg.sattn:
            bias = torch.addcmul(cpad, s.a_cc.to(dt)[None, :, None, None], f["scc_h"])
            x = s.s(x, s.ns(x), bias)
        return s.f(x), mem


class Net(nn.Module):
    def __init__(s, nx, cfg):
        super().__init__()
        d = cfg.d; s.cfg = cfg
        s.item = nn.Linear(128, d)
        s.cat = nn.Embedding(NCAT, d); s.typ = nn.Embedding(NTYPE, d); s.src = nn.Embedding(NSRC, d); s.pos = nn.Embedding(260, d)
        s.user = nn.Linear(128, d); s.anon = nn.Embedding(2, d); s.dom = nn.Embedding(2, d)
        s.inp = nn.Sequential(nn.Linear(nx, cfg.dx), nn.GELU(), nn.Linear(cfg.dx, d))
        s.nin = nn.LayerNorm(d); s.nh_in = nn.LayerNorm(d)
        s.drop = nn.Dropout(cfg.drop)
        s.henc = nn.ModuleList([nn.TransformerEncoderLayer(d, cfg.nh, 4 * d, cfg.drop, activation="gelu", batch_first=True, norm_first=True)
                                for _ in range(cfg.lh)])
        s.layers = nn.ModuleList([Layer(d, cfg.nh, cfg.drop, cfg) for _ in range(cfg.L)])
        s.out_n = nn.LayerNorm(d); s.out = nn.Linear(d, 1)
        if getattr(cfg, "hx", 0):        # item statistics of history events (stage 2)
            s.hxp = nn.Sequential(nn.Linear(cfg.hx, d), nn.GELU(), nn.Linear(d, d)); nn.init.zeros_(s.hxp[-1].weight); nn.init.zeros_(s.hxp[-1].bias)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        if getattr(cfg, "pal", 0):       # position-bias tower: added to the score in the click loss only, never at inference
            s.pal_pos = nn.Embedding(2 * 301, 1); s.pal_end = nn.Embedding(2 * 12, 1); s.pal_mix = nn.Embedding(2 * 301, 1)
            for e in (s.pal_pos, s.pal_end, s.pal_mix):
                nn.init.zeros_(e.weight)
        if getattr(cfg, "corr", 0):      # additive per-candidate correction on the raw inputs (trained on clicks, backbone frozen)
            s.corr = nn.Sequential(nn.Linear(nx, cfg.corr), nn.GELU(), nn.Dropout(cfg.drop), nn.Linear(cfg.corr, cfg.corr // 2), nn.GELU(), nn.Linear(cfg.corr // 2, 1))
            nn.init.zeros_(s.corr[-1].weight); nn.init.zeros_(s.corr[-1].bias)
        for e in (s.cat, s.typ, s.src, s.pos, s.anon, s.dom):
            nn.init.normal_(e.weight, std=0.02)

    def pal_bias(s, b):
        """Additive bias of the shown position: separate tables for random-order and production-order feeds; terms: position,
        distance to the end of the feed (the feed is cut at the last click), relative position bucket."""
        pos = b["pos"].long(); M = b["M"].long()[:, None]; dom = b["dom"].long()[:, None]
        end = (M - 1 - pos).clamp(0, 11); rel = (pos * 300 // M.clamp(min=1)).clamp(0, 300)
        return (s.pal_pos(pos + 301 * dom) + s.pal_end(end + 12 * dom) + s.pal_mix(rel + 301 * dom)).squeeze(-1)

    def forward(s, b, f):
        cfg = s.cfg
        cmask, hmask = f["cmask"], f["hmask"]
        dom = b["dom"].long() if cfg.dom else torch.ones_like(b["dom"].long())
        x = s.inp(f["X"]) + s.cat(b["ccat"].long())
        if cfg.cemb:
            x = x + s.item(f["cn"])
        x = s.drop(s.nin(x + s.dom(dom)[:, None, :]))
        if cfg.xattn:
            Hm = b["hcat"].shape[1]
            h = s.item(f["hn"]) + s.cat(b["hcat"].long()) + s.typ(b["htype"].long()) + s.src(b["hsrc"].long().clamp(0, NSRC - 1)) \
                + s.pos(torch.arange(Hm, device=x.device))[None]
            if getattr(cfg, "hx", 0):
                h = h + s.hxp(b["hx"].float())
            u = s.user(f["un"]) + s.anon(b["anon"].long()) + s.dom(dom)
            mem = s.drop(s.nh_in(torch.cat([u[:, None, :], h], 1)))
            for l in s.henc:
                mem = l(mem, src_key_padding_mask=~hmask)
            hpad = torch.zeros(hmask.shape, device=x.device, dtype=x.dtype).masked_fill(~hmask, float("-inf"))[:, None, None, :]
            f["sim_h"] = f["sim"][:, None].to(x.dtype); f["eq_h"] = f["eq"][:, None].to(x.dtype)
        else:
            mem = hpad = None
        cpad = torch.zeros(cmask.shape, device=x.device, dtype=x.dtype).masked_fill(~cmask, float("-inf"))[:, None, None, :]
        f["scc_h"] = f["scc"][:, None].to(x.dtype)
        for l in s.layers:
            x, mem = l(x, mem, f, hpad, cpad)
        o = s.out(s.out_n(x)).squeeze(-1)
        if getattr(cfg, "corr", 0):
            o = o + s.corr(f["X"]).squeeze(-1)
        return o


# ------------------------------------------------------------------ loss / eval
_IDCG = torch.cumsum(1.0 / torch.log2(torch.arange(301).float() + 2.0), 0)


def loss_fn(s, b, cmask, cfg):
    s = s.float(); y = b["y"]
    sm = s.masked_fill(~cmask, -1e4)
    npos = y.sum(-1).clamp(min=1)
    if cfg.loss == "sm":
        tgt = y / npos[:, None]
        if cfg.distill > 0 and "t" in b:
            q = torch.softmax((b["t"] / cfg.dT).masked_fill(~cmask, -1e4), -1)
            tgt = (1 - cfg.distill) * tgt + cfg.distill * q
        l = -(F.log_softmax(sm, -1) * tgt).sum(-1)
    else:   # exclusive softmax: a click competes only with non-clicked candidates, weight 1 / IDCG(n clicks)
        lse = torch.logsumexp(sm.masked_fill(y > 0, -1e4), -1, keepdim=True)
        l = (F.softplus(lse - s) * y).sum(-1) / _IDCG.to(s.device)[(npos.long() - 1).clamp(0, 300)]
        if cfg.distill > 0 and "t" in b:
            q = torch.softmax((b["t"] / cfg.dT).masked_fill(~cmask, -1e4), -1)
            l = (1 - cfg.distill) * l - cfg.distill * (F.log_softmax(sm, -1) * q).sum(-1)
    n = cmask.sum(-1)
    if cfg.dmse > 0 and "t" in b:      # regress the feed-centred teacher logit
        sc = (s - (s * cmask).sum(-1, keepdim=True) / n[:, None]) * cmask
        l = l + cfg.dmse * ((sc - b["t"] * cmask) ** 2).sum(-1) / n
    anchor = ((s * cmask) ** 2).sum(-1) / n
    return (l + 1e-3 * anchor).mean()


@torch.no_grad()
def predict(model, sp, ids, cfg, dev="cuda", bs=256):
    """Scores of the feeds `ids`, concatenated in the order of `ids`."""
    model.eval(); sp.vcap = getattr(cfg, "vcap", 0)
    M = sp.M[ids]; coff = np.cumsum(M) - M; out = np.zeros(int(M.sum()), np.float32)
    order = np.argsort(M, kind="stable")
    pb = [order[i:i + bs] for i in range(0, len(order), bs)]
    dl = loader(sp, [ids[p] for p in pb], cfg.hcap, workers=8, use_cols=cfg.use_cols)
    for p, b in zip(pb, dl):
        b = to_dev(b, dev); f = feats(b, cfg)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = model(b, f)
        dst, _, _ = _ragged(coff[p], M[p])
        out[dst] = s.float()[f["cmask"]].cpu().numpy()
    return out


def targets_of(sp, ids):
    src, _, _ = _ragged(sp.coff[ids], sp.M[ids])
    return np.asarray(sp.y[np.sort(src)]) if False else np.asarray(sp.y[src])


def ndcg(scores, sp, ids):
    return kit.ndcg_per_feed(scores, targets_of(sp, ids), sp.M[ids])


def holdout_ids(tr):
    return np.where((tr.day >= 20713) & (tr.prand > 0.5) & (tr.M >= 50))[0]


def get_cfg(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dbg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.2)       # share of train feeds
    ap.add_argument("--use_holdout", type=int, default=0)    # 1: train on the hold-out feeds too (final models)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--dx", type=int, default=512)
    ap.add_argument("--nh", type=int, default=8)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--lh", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--hcap", type=int, default=128)
    ap.add_argument("--xattn", type=int, default=1)
    ap.add_argument("--sattn", type=int, default=1)
    ap.add_argument("--cemb", type=int, default=1)
    ap.add_argument("--dom", type=int, default=0)
    ap.add_argument("--corr", type=int, default=0)          # width of the additive correction branch (0 = none)
    ap.add_argument("--freeze_base", type=int, default=0)   # 1: train only the correction branch
    ap.add_argument("--comp2", type=int, default=0)
    ap.add_argument("--knrm", type=int, default=0)
    ap.add_argument("--h2c", type=int, default=0)
    ap.add_argument("--sim_init", type=float, default=16.0)
    ap.add_argument("--loss", default="sm")
    ap.add_argument("--distill", type=float, default=0.0)
    ap.add_argument("--dT", type=float, default=1.0)
    ap.add_argument("--dmse", type=float, default=0.0)
    ap.add_argument("--feats", default="base")              # base | all | comma list
    ap.add_argument("--min_day", type=int, default=0)
    ap.add_argument("--rand_only", type=int, default=0)
    ap.add_argument("--save_pred", type=int, default=0)
    ap.add_argument("--evals", type=int, default=2)          # evaluations per epoch
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--init", default="")
    ap.add_argument("--init_arch", type=int, default=0)
    ap.add_argument("--feats_ft", default="")               # comma list of columns added to the base set when fine-tuning from --init
    ap.add_argument("--dom_ft", type=int, default=0)         # 1: switch the feed-type flag (random / production order) on when fine-tuning a model trained without it
    ap.add_argument("--trunc", type=int, default=0)          # >0: add synthetic short feeds (prefixes of long random feeds), max prefix length
    ap.add_argument("--min_m", type=int, default=0)          # train only on feeds with M >= min_m (plus the synthetic short ones)
    ap.add_argument("--vcap", type=int, default=0)           # keep only this many newest view events of the history (0 = all)
    ap.add_argument("--pal", type=int, default=0)            # 1: position-bias tower in the click loss (needs train cand_pos)
    ap.add_argument("--pal_lr", type=float, default=0.02)    # learning rate of the position-bias tables
    ap.add_argument("--hx", type=int, default=0)             # number of extra history-event columns (prep/<split>/hx.npy)
    ap.add_argument("--memfrac", type=float, default=0.0)
    ap.add_argument("--mcap", type=int, default=0)
    ap.add_argument("--extra", default="")                 # extra candidate columns: prep/<split>/extra_<name>.npy (stage 2)
    ap.add_argument("--teacher", default="")               # path of another teacher file (float32 per train candidate)
    return ap.parse_args(argv)


BASE_FEATS = ("f1 f2 f3 f4 f5 f1_miss f2_miss f3_miss enc_has seq_cv_invd20 seq_cv_pop seq_cv_norm it_hist_all_luo it_hist_et1_luo it_hist_et2_luo "
              "it_hist_et3_luo it_hist_et4_luo tj_nx_has tj_nx_d tj_nx_sign tj_nx_lgap tj_nlater tj_pv_has tj_pv_d tj_pv_lgap tj_last_d tj_dens "
              "it_hist_bef_all it_hist_bef_et1 it_hist_bef_et2 it_hist_bef_et3 it_hist_bef_et4 it_hist_aftp_all it_hist_aftp_et1 it_hist_aftp_et2 "
              "it_hist_aftp_et3 it_hist_aftp_et4 enc_fe_z enc_new_z enc_fe_raw enc_new_raw enc_hmax_raw").split()


def pick_cols(cfg, cols):
    if cfg.feats == "all":
        names = list(cols)
    elif cfg.feats == "base":
        names = BASE_FEATS
    else:
        names = BASE_FEATS + [c for c in cfg.feats.split(",") if c]
    return [cols.index(n) for n in names]


def main():
    cfg = get_cfg()
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    if cfg.memfrac > 0:
        torch.cuda.set_per_process_memory_fraction(cfg.memfrac)
    out_dir = f"{WORK}/runs/{cfg.name}"; os.makedirs(out_dir, exist_ok=True)
    log = open(f"{out_dir}/log.txt", "a")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

    if cfg.init and cfg.init_arch:      # take the architecture of the initial checkpoint
        ic = torch.load(cfg.init, map_location="cpu")["cfg"]
        for k in ("d", "dx", "nh", "L", "lh", "hcap", "xattn", "sattn", "cemb", "dom", "comp2", "knrm", "h2c", "feats", "sim_init", "vcap", "hx"):
            if k in ic:
                setattr(cfg, k, ic[k])
    if cfg.dom_ft:
        cfg.dom = 1
    if cfg.feats_ft:      # extra ready columns switched on at the click fine-tuning step (zero-initialised inputs)
        cfg.feats = cfg.feats_ft
    P("cfg", json.dumps(vars(cfg)))
    tr, va, te = Split("train"), Split("val"), Split("test")
    cfg.use_cols = pick_cols(cfg, tr.cols)
    tr.vcap = va.vcap = te.vcap = cfg.vcap
    tr.use_pos = bool(cfg.pal)
    if cfg.teacher:
        tr.teacher = np.load(cfg.teacher, mmap_mode="r")
    if cfg.hx:
        for sp in (tr, va, te):
            sp.hx = np.load(f"{PREP}/{sp.name}/hx.npy", mmap_mode="r"); assert sp.hx.shape[1] == cfg.hx
    nextra = 0
    if cfg.extra:
        for sp in (tr, va, te):
            sp.extra = np.load(f"{PREP}/{sp.name}/extra_{cfg.extra}.npy", mmap_mode="r")
        nextra = tr.extra.shape[1]
    nx = (len(cfg.use_cols) + nextra + n_dyn(cfg)) * 3
    hold = holdout_ids(tr)
    sel = np.ones(tr.n, bool)
    if not cfg.use_holdout:
        sel[hold] = False
    sel0 = sel.copy()
    if cfg.frac < 1:
        sel &= np.random.default_rng(12345).random(tr.n) < cfg.frac      # the subset does not depend on the model seed
    if cfg.min_day:
        sel &= tr.day >= cfg.min_day
    if cfg.rand_only:
        sel &= tr.prand > 0.5
    if cfg.min_m:
        sel &= tr.M >= cfg.min_m
    ids = np.where(sel)[0]
    trunc_src = np.where((tr.prand > 0.5) & (tr.M >= 50) & sel0)[0] if cfg.trunc else None     # reliable random-order feeds, hold-out excluded
    hold_eval = hold[np.random.default_rng(1).permutation(len(hold))[:20000]]; hold_eval.sort()
    va_ids = np.arange(va.n)
    P(f"train feeds {len(ids):,}, holdout {len(hold):,} (eval {len(hold_eval):,}), nx {nx}")

    model = Net(nx, cfg).to(dev)
    if cfg.init:
        sd = torch.load(cfg.init, map_location=dev)["model"]; w = sd["inp.0.weight"]
        if w.shape[1] != nx:      # new columns are appended after the old ready columns in each of the 3 blocks (raw, z, rank): zero weights for them
            n1b = nx // 3; n0b = w.shape[1] // 3; k = n1b - n0b; F0 = n0b - n_dyn(cfg); assert k > 0 and F0 > 0
            w2 = torch.zeros(w.shape[0], nx, device=w.device, dtype=w.dtype)
            for blk in range(3):
                w2[:, blk * n1b: blk * n1b + F0] = w[:, blk * n0b: blk * n0b + F0]
                w2[:, blk * n1b + F0 + k: (blk + 1) * n1b] = w[:, blk * n0b + F0: (blk + 1) * n0b]
            sd = dict(sd); sd["inp.0.weight"] = w2; P(f"input layer widened: {k} new columns, zero-initialised")
        print("init:", model.load_state_dict(sd, strict=False))
        if cfg.dom_ft:      # the pretrained model always used row 1 of the flag embedding: start row 0 (production order) from it
            with torch.no_grad():
                model.dom.weight[0].copy_(model.dom.weight[1])
    if cfg.freeze_base:
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("corr."))
    ema = Net(nx, cfg).to(dev); ema.load_state_dict(model.state_dict()); ema.requires_grad_(False)
    P("params", sum(p.numel() for p in model.parameters()))
    ispal = lambda n: n.startswith("pal_")
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and p.requires_grad and not ispal(n)]; nodecay = [p for n, p in model.named_parameters() if p.ndim < 2 and p.requires_grad]
    palp = [p for n, p in model.named_parameters() if ispal(n)]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg.wd), dict(params=nodecay, weight_decay=0)] + ([dict(params=palp, weight_decay=0, pal=1)] if palp else []), lr=cfg.lr, betas=(0.9, 0.98), fused=True)
    ema_p = list(ema.parameters()); model_p = list(model.parameters())
    steps_ep = math.ceil(len(ids) / cfg.bs); total = int(steps_ep * cfg.epochs)
    sched = lambda it: min(1.0, (it + 1) / cfg.warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, it / total)))
    rng = np.random.default_rng(cfg.seed + 1000)
    it = 0; t0 = time.time(); la = 0.0; ln = 0
    eval_every = max(1, steps_ep // cfg.evals)

    def evaluate(tag):
        r = {}
        for nm, m in (("ema", ema),):
            sv = predict(m, va, va_ids, cfg); sh = predict(m, tr, hold_eval, cfg)
            r[nm] = (ndcg(sv, va, va_ids).mean(), ndcg(sh, tr, hold_eval).mean())
        P(f"EVAL {tag} it {it} ep {it / steps_ep:.2f} val {r['ema'][0]:.5f} hold {r['ema'][1]:.5f} loss {la / max(ln, 1):.4f} t {time.time() - t0:.0f}s")
        return r["ema"]

    done = False
    while not done:
        ids_ep = ids
        if cfg.trunc:
            vids = sample_trunc(tr, trunc_src, rng, kmax=cfg.trunc); ids_ep = np.concatenate([ids, vids])
            if it == 0:
                P(f"synthetic short feeds this epoch: {len(vids):,} (prefix length mean {tr.cutK[vids - tr.n].mean():.1f})")
        dl = loader(tr, train_batches(tr, ids_ep, cfg.bs, rng, mcap=cfg.mcap), cfg.hcap, workers=cfg.workers, use_cols=cfg.use_cols)
        for b in dl:
            if it >= total:
                done = True; break
            if cfg.freeze_base:
                model.eval(); model.corr.train()
            else:
                model.train()
            b = to_dev(b, dev); f = feats(b, cfg)
            for g in opt.param_groups:
                g["lr"] = (cfg.pal_lr if g.get("pal") else cfg.lr) * sched(it)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(b, f)
            if cfg.pal:
                s = s.float() + model.pal_bias(b)
            loss = loss_fn(s, b, f["cmask"], cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                dcy = min(cfg.ema, (1 + it) / (10 + it))
                torch._foreach_lerp_(ema_p, model_p, 1 - dcy)
            la += loss.item() if it % 20 == 0 else 0; ln += it % 20 == 0
            it += 1
            if it % 200 == 0:
                P(f"it {it}/{total} loss {la / max(ln, 1):.4f} {it / (time.time() - t0):.2f} it/s")
            if it % eval_every == 0 and it < total - 50:
                evaluate("mid"); la = 0.0; ln = 0
        del dl
    v, h = evaluate("final")
    torch.save(dict(model=ema.state_dict(), cfg=vars(cfg), nx=nx), f"{out_dir}/ema.pt")
    if cfg.save_pred:
        np.save(f"{out_dir}/val.npy", predict(ema, va, va_ids, cfg))
        np.save(f"{out_dir}/test.npy", predict(ema, te, np.arange(te.n), cfg))
        np.save(f"{out_dir}/hold.npy", predict(ema, tr, hold, cfg))
    with open(f"{WORK}/runs/results.tsv", "a") as fh:
        fh.write(f"{cfg.name}\t{v:.5f}\t{h:.5f}\t{time.time() - t0:.0f}\t{json.dumps(vars(cfg))}\n")
    P("DONE")


if __name__ == "__main__":
    main()
