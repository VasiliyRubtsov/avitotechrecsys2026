#!/usr/bin/env python3
"""Self-supervised trajectory encoder (agent D implementation of the idea in the public hivaze write-up).

A causal transformer reads a history snapshot oldest -> newest. From the state after event t it must pick the user's
next new item among sampled negatives; two heads: "fe" (next new item opened from a feed, type 1 / source 1) and
"new" (next new item of any kind, weight 0.5). Items are represented by content embedding + category + an ID
embedding (items seen >= 3 times in the corpus; dropped at random for 30% of items in training).

  python src/encoder.py train CORPUS [--epochs 2] [--device cuda:0]      -> /root/work/enc/<corpus>/model.pt
  python src/encoder.py score CORPUS SPLIT [--days A B]                 -> feat/<split>/enc_{fe,new,hmax}.npy
      (train rows are scored block by block with the model of their block: `score w1 train --days 20705 20708`;
       rows that no model scores stay NaN)
Ranker inputs made of the raw scores (within-feed z etc.) are built by `python src/encoder.py inputs SPLIT`.
"""
import argparse, math, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import FEAT, flat, read_feeds

ENC = os.environ.get("AVITO_ENC", "/root/work/enc")
N_CAT, N_ET, N_ES = 64, 11, 32


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def rotary(length, hd, device):
    inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    return ang.cos(), ang.sin()


def rot(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, :x.shape[2]], sin[None, None, :x.shape[2]]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class CausalBlock(nn.Module):
    def __init__(self, d, nh, drop):
        super().__init__()
        self.nh, self.p = nh, drop
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, cos, sin):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.nh, d // self.nh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rot(q, cos, sin), rot(k, cos, sin), v, is_causal=True,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class Encoder(nn.Module):
    def __init__(self, n_id, d=384, nl=4, nh=6, d_id=64, drop=0.05):
        super().__init__()
        self.cfg = dict(n_id=n_id, d=d, nl=nl, nh=nh, d_id=d_id, drop=drop)
        self.content = nn.Sequential(nn.Linear(128, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.missing = nn.Parameter(torch.zeros(d))
        self.cat = nn.Embedding(N_CAT, d)
        self.id_emb = nn.Embedding(n_id + 1, d_id, sparse=True, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()
        self.id_proj = nn.Linear(d_id, d, bias=False)
        self.et, self.es = nn.Embedding(N_ET, d), nn.Embedding(N_ES, d)
        self.bos = nn.Parameter(torch.randn(d) * 0.02)
        self.blocks = nn.ModuleList(CausalBlock(d, nh, drop) for _ in range(nl))
        self.lnf = nn.LayerNorm(d)
        self.heads = nn.ModuleDict({k: nn.Linear(d, d) for k in ("fe", "new")})
        self.out_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.hd = d // nh

    def item_rep(self, emb_i8, has, cat, slot, id_drop=0.0):
        e = emb_i8.float()
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        r = self.content(e)
        r = torch.where(has[..., None], r, self.missing.to(r.dtype)) + self.cat(cat)
        if id_drop > 0 and self.training:
            slot = torch.where(torch.rand(slot.shape, device=slot.device) < id_drop, torch.zeros_like(slot), slot)
        return r + self.id_proj(self.id_emb(slot))

    def out_vec(self, rep):
        return F.normalize(self.out_proj(rep).float(), dim=-1)

    def encode(self, rep, et, es):
        x = rep + self.et(et) + self.es(es)
        x = torch.cat([self.bos.to(x.dtype).expand(x.shape[0], 1, -1), x], 1)
        cos, sin = rotary(x.shape[1], self.hd, x.device)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.lnf(x)

    def query(self, h, head):
        return F.normalize(self.heads[head](h).float(), dim=-1)


class Items:
    """Item tables on the device: content, has-content, category, ID slot (per corpus), log sampling frequency."""

    def __init__(self, dev, corpus, min_count=8):
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        # the 14 GB content table stays in host memory; each call gathers its rows and ships them to the GPU
        self.content = torch.from_numpy(np.load(f"{ENC}/content.npy"))
        self.has = T(np.load(f"{ENC}/has.npy"))
        self.dev = dev
        N = len(self.has)
        icat = np.zeros(N, np.int8)
        for s in ("train", "val", "test"):
            for kind in ("cand", "hist"):
                icat[flat(s, f"{kind}_item_id")] = flat(s, f"{kind}_category_id")
        self.icat = T(icat)
        cnt = np.load(f"{ENC}/{corpus}/item_count.npy")
        ids = np.flatnonzero(cnt >= min_count)                      # items that own an ID row
        slot = np.zeros(N, np.int32); slot[ids] = np.arange(1, len(ids) + 1)
        self.slot, self.n_id = T(slot), len(ids)
        self.logq = T(np.log(cnt.astype(np.float32) + 1.0))

    def rep(self, model, item, id_drop=0.0):
        it = item.long()
        emb = self.content[it.cpu()].to(self.dev, non_blocking=True)
        return model.item_rep(emb, self.has[it], self.icat[it].long(), self.slot[it].long(), id_drop)


def train(a):
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    d = f"{ENC}/{a.corpus}"
    items = Items(dev, a.corpus, a.min_count)
    T = lambda n, dt=None: torch.from_numpy(np.load(f"{d}/{n}.npy").astype(dt) if dt else np.load(f"{d}/{n}.npy")).to(dev)
    seq_off, seq_len = np.load(f"{d}/seq_off.npy"), np.load(f"{d}/seq_len.npy")
    t_off = torch.from_numpy(seq_off).to(dev)
    tok_item, tok_et, tok_es = T("item"), T("et"), T("es")
    tgt = {"new": T("tgt_new"), "fe": T("tgt_fe")}
    model = Encoder(items.n_id, a.d, a.layers, a.heads, a.d_id, 0.05).to(dev)
    sparse = list(model.id_emb.parameters()); dense = [p for n, p in model.named_parameters() if not n.startswith("id_emb.")]
    opt = torch.optim.AdamW(dense, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    opt_id = torch.optim.SparseAdam(sparse, lr=a.id_lr)
    # batches: sequences bucketed by length (multiples of 32), token budget per batch
    bucket = (seq_len + 31) // 32 * 32

    def epoch_batches():
        out = []
        for L in np.unique(bucket):
            idx = rng.permutation(np.flatnonzero(bucket == L))
            per = max(1, a.token_budget // int(L))
            out += [idx[i:i + per] for i in range(0, len(idx), per)]
        return [out[i] for i in rng.permutation(len(out))]

    plans = [epoch_batches() for _ in range(math.ceil(a.epochs))]
    total = int(len(plans[0]) * a.epochs); plan = [b for p in plans for b in p][:total]
    log(f"corpus {a.corpus}: {len(seq_len):,} sequences, {len(tok_item):,} events, {items.n_id:,} ID rows; "
        f"{total} steps; params (dense) {sum(p.numel() for p in dense):,}")
    t_len = torch.from_numpy(seq_len).to(dev)
    n_tok = len(tok_item); t0 = time.time(); acc = {"fe": 0.0, "new": 0.0}; nacc = 0
    model.train()
    for step, sb in enumerate(plan):
        f = 1.0 if step >= 300 else (step + 1) / 300
        f *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total))
        for g in opt.param_groups: g["lr"] = a.lr * f
        for g in opt_id.param_groups: g["lr"] = a.id_lr * f
        sb = torch.from_numpy(sb).to(dev)
        L = int(t_len[sb].max())
        pos = torch.arange(L, device=dev)[None]
        mask = pos < t_len[sb][:, None]
        idx = (t_off[sb][:, None] + pos).clamp_max(n_tok - 1)
        it = torch.where(mask, tok_item[idx], 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rep = items.rep(model, it, a.id_dropout)
            h = model.encode(rep, torch.where(mask, tok_et[idx].long(), 0), torch.where(mask, tok_es[idx].long(), 0))[:, 1:]
        # supervised positions and targets of each head
        sel = {}
        for k in ("fe", "new"):
            tg = torch.where(mask, tgt[k][idx], -1)
            p = (tg >= 0).nonzero(as_tuple=False)
            if len(p) > a.max_positions:
                p = p[torch.randperm(len(p), device=dev)[:a.max_positions]]
            sel[k] = (p, tg[p[:, 0], p[:, 1]])
        pool = torch.cat([sel["fe"][1][torch.randint(len(sel["fe"][1]), (a.neg_fe,), device=dev)] if len(sel["fe"][1]) else sel["new"][1][:0],
                          sel["new"][1][torch.randint(len(sel["new"][1]), (a.neg_new,), device=dev)],
                          tok_item[torch.randint(n_tok, (a.neg_uni,), device=dev)]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vn = model.out_vec(items.rep(model, pool, a.id_dropout))
        scale = model.logit_scale.exp().clamp_max(100.0)
        loss = 0.0
        for k, w in (("fe", 1.0), ("new", a.new_weight)):
            p, tg_k = sel[k]
            if len(tg_k) == 0:
                continue
            q = model.query(h[p[:, 0], p[:, 1]], k)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vp = model.out_vec(items.rep(model, tg_k, a.id_dropout))
            lp = scale * (q * vp).sum(-1) - items.logq[tg_k.long()]
            ln = (scale * (q @ vn.T)).sub_(items.logq[pool.long()][None])
            ln.masked_fill_(pool[None] == tg_k[:, None], -1e4)
            lk = (torch.logaddexp(lp, torch.logsumexp(ln, 1)) - lp).mean()
            loss = loss + w * lk
            if step % 50 == 0:
                with torch.no_grad():
                    acc[k] += (lp[:2048, None] > ln[:2048]).float().mean().item()
        opt.zero_grad(set_to_none=True); opt_id.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense, 1.0)
        opt.step(); opt_id.step()
        if step % 50 == 0:
            nacc += 1
        if (step + 1) % 500 == 0 or step == total - 1:
            log(f"step {step + 1}/{total} loss {loss.item():.4f} beaten fe {acc['fe'] / max(nacc, 1):.4f} new {acc['new'] / max(nacc, 1):.4f} "
                f"scale {scale.item():.1f} {(time.time() - t0) / 60:.1f} min")
            acc = {"fe": 0.0, "new": 0.0}; nacc = 0
    torch.save(dict(model=model.state_dict(), cfg=model.cfg, min_count=a.min_count), f"{d}/model.pt")
    log("saved")


@torch.no_grad()
def score(a):
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(f"{ENC}/{a.corpus}/model.pt", map_location=dev, weights_only=False)
    items = Items(dev, a.corpus, ck.get("min_count", 8))
    model = Encoder(**ck["cfg"]).to(dev); model.load_state_dict(ck["model"]); model.eval()
    s = a.split
    f = read_feeds(s); M = f["M"].astype(np.int64); H = f["H"].astype(np.int64)
    feeds = np.arange(len(M))
    if a.days:
        day = (f["timestamp"].astype(np.int64) + 3 * 3600) // 86400
        feeds = feeds[(day >= a.days[0]) & (day < a.days[1])]
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    h_item, h_et, h_es = T(flat(s, "hist_item_id")), T(flat(s, "hist_event_type")), T(flat(s, "hist_event_source"))
    c_item = T(flat(s, "cand_item_id"))
    hoff, coff = T(f["hist_off"].astype(np.int64)), T(f["cand_off"].astype(np.int64))
    tH, tM = T(H), T(M)
    n = int(M.sum())
    out = {k: np.full(n, np.nan, np.float32) for k in ("fe", "new", "hmax")}
    order = feeds[np.argsort(H[feeds], kind="stable")]
    done = 0; t0 = time.time()
    for i in range(0, len(order), a.chunk):
        fb = T(order[i:i + a.chunk]); B = len(fb)
        L = max(int(tH[fb].max()), 1)
        pos = torch.arange(L, device=dev)[None]
        hl = tH[fb][:, None]
        mask = pos < hl
        # oldest -> newest: flat history is newest first
        idx = (hoff[fb][:, None] + (hl - 1 - pos)).clamp(0, len(h_item) - 1)
        it = torch.where(mask, h_item[idx], 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rep = items.rep(model, it)
            st = model.encode(rep, torch.where(mask, h_et[idx].long(), 0), torch.where(mask, h_es[idx].long(), 0))
            last = st[torch.arange(B, device=dev), tH[fb]]                     # state after the newest event (BOS if empty)
            hv = model.out_vec(rep)                                             # history items in item space [B, L, d]
        qf, qn = model.query(last, "fe"), model.query(last, "new")
        Mb = int(tM[fb].max())
        cpos = torch.arange(Mb, device=dev)[None]
        cmask = cpos < tM[fb][:, None]
        crow = (coff[fb][:, None] + cpos).clamp_max(n - 1)
        ci = torch.where(cmask, c_item[crow], 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cv = model.out_vec(items.rep(model, ci))
        scale = model.logit_scale.exp()
        sf = scale * torch.einsum("bd,bmd->bm", qf, cv); sn = scale * torch.einsum("bd,bmd->bm", qn, cv)
        # the 32 newest history items = the last 32 valid positions
        newest = mask & (pos >= hl - 32)
        sim = torch.einsum("bmd,bld->bml", cv, hv).masked_fill(~newest[:, None, :], -2.0).max(-1).values
        rows = crow[cmask].cpu().numpy()
        out["fe"][rows] = sf[cmask].float().cpu().numpy(); out["new"][rows] = sn[cmask].float().cpu().numpy()
        hm = sim[cmask].float().cpu().numpy(); hm[hm < -1.5] = np.nan
        out["hmax"][rows] = hm
        done += B
        if (i // a.chunk) % 50 == 0:
            log(f"scored {done:,}/{len(order):,} feeds ({(time.time() - t0) / 60:.1f} min)")
    os.makedirs(f"{FEAT}/{s}", exist_ok=True)
    for k, v in out.items():      # a block of train days goes to its own file; `merge` joins the blocks
        np.save(f"{FEAT}/{s}/enc_{k}_raw.{a.corpus}.npy" if a.days else f"{FEAT}/{s}/enc_{k}_raw.npy", v)
    log(f"{s}: scored rows {np.isfinite(out['fe']).mean():.3f}")


def merge(a):
    """Join the per-block score files of a split (rows that no block scored stay NaN)."""
    import glob
    s = a.split
    for k in ("fe", "new", "hmax"):
        parts = sorted(glob.glob(f"{FEAT}/{s}/enc_{k}_raw.w*.npy"))
        v = np.load(parts[0])
        for p in parts[1:]:
            o = np.load(p); m = np.isnan(v); v[m] = o[m]
        np.save(f"{FEAT}/{s}/enc_{k}_raw.npy", v)
        log(f"{s} enc_{k}: {len(parts)} blocks, scored share {np.isfinite(v).mean():.3f}")


def inputs(a):
    """Ranker inputs from the raw scores: within-feed z of fe/new (enc_fe_z, enc_new_z), raw copies (the model uses
    their within-feed rank and z only), enc_hmax, and the presence flag via NaN."""
    s = a.split
    f = read_feeds(s); M = f["M"].astype(np.int64); fid = np.repeat(np.arange(len(M)), M)
    for k in ("fe", "new"):
        x = np.load(f"{FEAT}/{s}/enc_{k}_raw.npy").astype(np.float64)
        ok = np.isfinite(x)
        cnt = np.maximum(np.bincount(fid, ok, minlength=len(M)), 1)
        mu = np.bincount(fid, np.where(ok, x, 0), minlength=len(M)) / cnt
        sd = np.sqrt(np.maximum(np.bincount(fid, np.where(ok, x * x, 0), minlength=len(M)) / cnt - mu ** 2, 0))
        z = np.where(ok, (x - mu[fid]) / (sd[fid] + 1e-6), np.nan)
        np.save(f"{FEAT}/{s}/enc_{k}_z.npy", z.astype(np.float32))
    log(f"{s}: inputs written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("corpus", nargs="?"); ap.add_argument("split", nargs="?")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0); ap.add_argument("--token_budget", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--id_lr", type=float, default=1e-2)
    ap.add_argument("--d", type=int, default=384); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6); ap.add_argument("--d_id", type=int, default=32)
    ap.add_argument("--min_count", type=int, default=8)
    ap.add_argument("--id_dropout", type=float, default=0.3); ap.add_argument("--new_weight", type=float, default=0.5)
    ap.add_argument("--neg_fe", type=int, default=3072); ap.add_argument("--neg_new", type=int, default=1024)
    ap.add_argument("--neg_uni", type=int, default=4096); ap.add_argument("--max_positions", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--days", type=int, nargs=2)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "score":
        score(a)
    elif a.cmd == "inputs":
        a.split = a.corpus
        inputs(a)
    elif a.cmd == "merge":
        a.split = a.corpus
        merge(a)
