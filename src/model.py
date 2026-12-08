"""Set-transformer feed ranker (agent D implementation).

Design follows the public write-up of the hivaze team (MIT): candidates attend to [user, history]
with a content-cosine attention prior, then to each other (no positions); a retrieval block looks
at the top-k most similar history events; score = MLP(token) + linear(dense block), heads in fp32;
an auxiliary head learns the production display order (training only).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

EMB, N_CAT, N_TYPE, N_SRC, MAX_HIST = 128, 64, 11, 32, 256
N_COMPUTED = 63
N_AGE = 12        # z2 / hx: age code of a history event (0 = own snapshot, 1.. = log2-hours since the snapshot it was recovered from)
PAD_LOGIT = -1e4


# ------------------------------------------------------------------ dense block (computed per batch)
def _z(x, w, cnt):
    mean = (x * w).sum(1, keepdim=True) / cnt
    var = (((x - mean) * w) ** 2).sum(1, keepdim=True) / cnt
    return (x - mean) / (var.sqrt() + 1e-4)


def _prank(x, mask, cnt):
    a, b, real = x[:, :, None], x[:, None, :], mask[:, None, :]
    below = ((b < a) & real).sum(-1).float()
    equal = ((b == a) & real).sum(-1).float() - 1.0
    return (below + 0.5 * equal) / (cnt - 1).clamp_min(1)


N_GRP = 6


@torch.no_grad()
def group_block(b):
    """f2 / f3 are user-level statistics shared by all candidates of one hidden item group (f3: category), f1 is
    shared by smaller groups. Columns: for f1, f2, f3 the share of the feed's candidates with exactly the same
    value, and a flag for being the only one."""
    mask = b["cmask"]; cnt = mask.float().sum(1, keepdim=True)
    cols = []
    for k in range(3):
        x = b["cnum"][..., k]
        same = ((x[:, :, None] == x[:, None, :]) & mask[:, None, :]).float().sum(-1)
        cols += [same / cnt, (same <= 1).float()]
    return torch.stack(cols, -1)


N_HX = 14


OWN_VIEW = True      # False (inference experiments only): the standard columns are computed over the whole stitched history


def own_view(b):
    """z2 / hx: with a stitched history (own snapshot first, then older events recovered from earlier snapshots of the same
    user) the standard columns keep describing the feed's own snapshot only -> a view of the batch cut to it."""
    if b.get("hlen0") is None or not OWN_VIEW:
        return b
    K0 = min(b["hmask"].shape[1], MAX_HIST)
    own = torch.arange(K0, device=b["hmask"].device)[None] < b["hlen0"][:, None]
    v = dict(b)
    v.update(hmask=b["hmask"][:, :K0] & own, hhas=b["hhas"][:, :K0] & own, hunit=b["hunit"][:, :K0],
             htype=b["htype"][:, :K0], hcat=b["hcat"][:, :K0], hsrc=b["hsrc"][:, :K0], hlen=b["hlen0"])
    return v


@torch.no_grad()
def hx_block(b):
    """z2 / hx: 14 columns about the recovered (older) part of the history. Zero when the feed has none."""
    mask = b["cmask"]; w = mask.float(); cnt = w.sum(1, keepdim=True)
    K = b["hmask"].shape[1]
    ext = b["hmask"] & (torch.arange(K, device=mask.device)[None] >= b["hlen0"][:, None])          # [B, K]
    has = b["hhas"] & ext
    n_ext = ext.float().sum(1, keepdim=True); any_ext = (n_ext > 0).float()
    cos = torch.einsum("bmd,bkd->bmk", b["cunit"], b["hunit"])
    absent = torch.tensor(-1.5, device=cos.device)
    masked = torch.where(has[:, None, :], cos, absent)
    best = masked.max(-1).values
    top3 = masked.topk(min(3, K), dim=-1).values.mean(-1)
    best1 = torch.where((has & (b["htype"] == 1))[:, None, :], cos, absent).max(-1).values
    hall = b["hhas"]
    best_all = torch.where(hall[:, None, :], cos, absent).max(-1).values
    same = (b["ccat"][:, :, None] == b["hcat"][:, None, :]) & ext[:, None, :]
    c = same.float().sum(-1)
    age = torch.where(ext, b["hage"], torch.full_like(b["hage"], 99)).min(1, keepdim=True).values.float()      # newest recovered
    age = torch.where(n_ext > 0, age, torch.zeros_like(age))
    ones = torch.ones_like(best)
    cols = [any_ext * ones, torch.log1p(n_ext) * ones, age / 10.0 * ones, best, top3, best1, torch.log1p(c),
            c / n_ext.clamp_min(1), torch.log1p((same & (b["htype"] == 1)[:, None, :]).float().sum(-1)),
            _z(best, w, cnt), _prank(best, mask, cnt), best_all, _z(best_all, w, cnt), _prank(best_all, mask, cnt)]
    out = torch.stack(cols, -1)
    out[..., 3:11] = out[..., 3:11] * any_ext[..., None]
    assert out.shape[-1] == N_HX
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def dense_block(b, ranked=(), raw=None, ctx=False, grp=False, hx=False):
    """[B, M, 63 + n_view] float32. ``ranked``: indices of inputs that also get within-feed rank & z;
    ``raw``: indices of inputs entering as stored (default all)."""
    full = b
    b = own_view(b)
    mask = b["cmask"]; w = mask.float(); cnt = w.sum(1, keepdim=True)
    cols = []
    for k in range(5):
        x = b["cnum"][..., k]
        cols += [x, _z(x, w, cnt), _prank(x, mask, cnt)]
    noemb = b["cnoemb"].float()
    cols += [noemb, torch.log1p(b["cemb"].norm(dim=-1)) * (1 - noemb)]
    cos_u = torch.einsum("bmd,bd->bm", b["cunit"], b["uunit"])
    cols += [cos_u, torch.einsum("bmd,bd->bm", b["cemb"], b["uemb"]) / 1e4]
    # similarity to history
    has = b["hhas"]
    cos = torch.einsum("bmd,bkd->bmk", b["cunit"], b["hunit"])
    absent = torch.tensor(-1.5, device=cos.device)
    masked = torch.where(has[:, None, :], cos, absent)
    K = cos.shape[-1]
    nval = has.float().sum(-1, keepdim=True)
    best = masked.max(-1).values
    softmax = torch.logsumexp(torch.where(has[:, None, :], 5 * cos, torch.tensor(-1e4, device=cos.device)), -1) / 5
    softmax = torch.where(nval > 0, softmax - torch.log(nval.clamp_min(1)) / 5, absent)
    top3 = masked.topk(min(3, K), dim=-1).values.mean(-1)
    cols += [best, masked[:, :, :8].max(-1).values, masked[:, :, :32].max(-1).values,
             (cos * has[:, None, :]).sum(-1) / nval.clamp_min(1), softmax, top3]
    et = b["htype"]
    for t in range(1, N_TYPE):
        cols.append(torch.where((has & (et == t))[:, None, :], cos, absent).max(-1).values)
    # category affinity
    same = (b["ccat"][:, :, None] == b["hcat"][:, None, :]) & b["hmask"][:, None, :]
    c = same.float().sum(-1)
    hl = b["hlen"].float()[:, None]
    logc = torch.log1p(c)
    cols += [logc, c / hl.clamp_min(1)]
    for t in range(1, N_TYPE):
        cols.append(torch.log1p((same & (et == t)[:, None, :]).float().sum(-1)))
    slots = torch.arange(K, device=c.device)
    newest = torch.where(same, slots, K).min(-1).values.float()
    cols.append(torch.where(newest < K, 1.0 / (1.0 + newest), torch.zeros_like(newest)))
    cat = b["ccat"]
    share = ((cat[:, :, None] == cat[:, None, :]) & mask[:, None, :]).float().sum(-1) / cnt
    logh = torch.log1p(hl).expand_as(share)
    cols += [share, torch.log(cnt).expand_as(share), logh]
    for x in (cos_u, best, softmax, top3, logc):
        cols += [_z(x, w, cnt), _prank(x, mask, cnt)]
    anon = b["anon"].float()[:, None].expand_as(share)
    cols += [anon, anon * logh]
    blk = torch.stack(cols, -1)
    assert blk.shape[-1] == N_COMPUTED
    if ctx:
        blk = torch.cat([blk, context_block(b, cos_u, b["cnum"][..., 0])], -1)
    if grp:
        blk = torch.cat([blk, group_block(b)], -1)
    if hx:
        blk = torch.cat([blk, hx_block(full)], -1)
    inp = b["inputs"]
    if inp is not None:
        rel = []
        for j in ranked:
            rel += [_prank(inp[..., j], mask, cnt), _z(inp[..., j], w, cnt)]
        keep = inp if raw is None else inp[..., list(raw)]
        blk = torch.cat([blk, keep] + ([torch.stack(rel, -1)] if rel else []), -1)
    return torch.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------ in-feed context (computed per batch)
N_CTX = 20


def _first_valid(hunit, ok, n):
    """The first n valid history events of each feed: unit embeddings [B, n, D] and their mask [B, n]."""
    sel = ok & (ok.long().cumsum(1) <= n)
    order = (~sel).to(torch.uint8).argsort(dim=1, stable=True)[:, :n]
    return hunit.gather(1, order[..., None].expand(-1, -1, hunit.shape[-1])), sel.gather(1, order)


def _compete(V, okc, H, okh, decay, tau):
    """Candidates compete for history items. V [B,M,D], H [B,n,D]. Returns dict of [B,M] columns."""
    B, M, _ = V.shape; n = H.shape[1]
    S = torch.einsum("bmd,bnd->bmn", V, H).masked_fill(~okc[..., None], -9.0)
    w = (decay ** torch.arange(n, device=V.device, dtype=torch.float32))[None] * okh.float()      # [B,n]
    wsum = w.sum(1, keepdim=True).clamp_min(1e-9)
    R = S.argsort(1, descending=True).argsort(1)                                                   # rank per item
    top2 = S.topk(2, dim=1).values                                                                 # [B,2,n]
    b1, b2 = top2[:, 0], top2[:, 1]
    soft = torch.exp((S - b1[:, None, :]) / tau) * okc[..., None].float()
    soft = soft / soft.sum(1, keepdim=True).clamp_min(1e-9)
    Sm = S.masked_fill(~okh[:, None, :], -9.0)
    jb = Sm.argmax(2)                                                                              # best item per cand
    rb = R.gather(2, jb[..., None]).squeeze(-1)
    sb = Sm.gather(2, jb[..., None]).squeeze(-1)
    other = torch.where(rb == 0, b2.gather(1, jb), b1.gather(1, jb))
    return dict(top1w=((R == 0).float() * w[:, None, :]).sum(-1) / wsum,
                rrw=(w[:, None, :] / (1.0 + R.float())).sum(-1) / wsum,
                bestrk=rb.float() / (okc.float().sum(1, keepdim=True) - 1).clamp_min(1),
                margin=sb - other,
                soft=(soft * w[:, None, :]).sum(-1) / wsum * okc.float().sum(1, keepdim=True),
                mutual=w.gather(1, jb) * (rb == 0).float() / wsum)


@torch.no_grad()
def context_block(b, cos_u, f1):
    """20 in-feed context columns: neighbours among the candidates (10) and competition of the candidates
    for the user's newest history items (10). Functions of one feed's embeddings only."""
    V = b["cunit"]; mask = b["cmask"]; okc = mask & ~b["cnoemb"]; okf = okc.float()
    B, M, D = V.shape
    hist, hhas = b["hunit"], b["hhas"]
    H32, ok32 = _first_valid(hist, hhas, 32)
    ch = torch.einsum("bmd,bnd->bmn", V, H32).masked_fill(~ok32[:, None, :], -9.0).max(-1).values   # best hist cos
    has_h = ok32.any(1, keepdim=True)
    S = torch.einsum("bmd,bnd->bmn", V, V)
    eye = torch.eye(M, dtype=torch.bool, device=V.device)[None]
    pair = okc[:, :, None] & okc[:, None, :] & ~eye
    nd_max = S.masked_fill(~pair, -2.0).max(-1).values
    w = torch.exp(20.0 * (S - 1.0)) * pair.float()
    ws = w.sum(-1).clamp_min(1e-9)
    knn_u = (w * cos_u[:, None, :]).sum(-1) / ws
    knn_h = (w * ch[:, None, :]).sum(-1) / ws
    knn_f1 = (w * f1[:, None, :]).sum(-1) / ws

    def top5(key):
        k = min(6, M)
        idx = key.masked_fill(~okc, -9.0).topk(k, dim=1).indices                                     # [B,k]
        okk = okc.gather(1, idx)
        s = S.gather(2, idx[:, None, :].expand(B, M, k)) * okk[:, None, :].float()
        isself = idx[:, None, :] == torch.arange(M, device=V.device)[None, :, None]
        anyself = isself.any(-1)
        cnt_all = okk.float().sum(1, keepdim=True)
        s_self = (s * isself.float()).sum(-1)
        with_self = (s.sum(-1) - s_self) / (cnt_all - 1).clamp_min(1)
        first5 = s[..., :k - 1].sum(-1) / okk[:, :k - 1].float().sum(1, keepdim=True).clamp_min(1)
        return torch.where(anyself, with_self, first5)

    fm = unit((V * okf[..., None]).sum(1))
    cfm = torch.einsum("bmd,bd->bm", V, fm)
    H10, ok10 = _first_valid(hist, hhas, 10)
    hm = unit((H10 * ok10[..., None].float()).sum(1))
    cols = [nd_max, top5(cos_u), top5(ch), knn_u, knn_h, knn_f1, cos_u - cfm,
            torch.einsum("bmd,bd->bm", V, hm) - cfm, cos_u - knn_u, ch - knn_h]
    hard = _compete(V, okc, H32, ok32, 0.85, 0.05)
    cols += [hard["top1w"], hard["rrw"], hard["bestrk"], hard["margin"], hard["soft"]]
    is1 = hhas & (b["htype"] == 1)
    H1, ok1 = _first_valid(hist, is1, 32)
    e1 = _compete(V, okc, H1, ok1, 0.85, 0.05)
    t10 = _compete(V, okc, H32, ok32, 0.85, 0.10)
    H128, ok128 = _first_valid(hist, hhas, 128)
    k128 = _compete(V, okc, H128, ok128, 0.95, 0.05)
    cols += [e1["rrw"], t10["mutual"], k128["soft"], e1["soft"], t10["soft"]]
    out = torch.stack(cols, -1)
    out = out * (okf * has_h.float())[..., None]      # no embedding / no history -> 0
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-3)


# ------------------------------------------------------------------ blocks
XB_REC = 10      # recency buckets of the pair-aware bias: 0 = the user token, 1 + floor(log2(1 + slot)) for history events


class GatedAttention(nn.Module):
    def __init__(self, d, heads, dropout, sim_bias=False, xb=False):
        super().__init__()
        self.h, self.p = heads, dropout
        self.q, self.k, self.v, self.o, self.gate = (nn.Linear(d, d) for _ in range(5))
        if sim_bias:
            self.sim_scale = nn.Parameter(torch.linspace(0.0, 8.0, heads))
        self.xb = bool(xb and sim_bias)
        if self.xb:
            # z2 / xb: the attention prior depends on the (candidate, event) pair through the cosine AND the event's type
            # and recency, plus a same-category term; all zero-initialised -> the base prior at the start
            self.type_scale, self.rec_scale = nn.Embedding(N_TYPE, heads), nn.Embedding(XB_REC, heads)
            self.cat_type, self.cat_rec = nn.Embedding(N_TYPE, heads), nn.Embedding(XB_REC, heads)
            for e in (self.type_scale, self.rec_scale, self.cat_type, self.cat_rec):
                nn.init.zeros_(e.weight)

    def forward(self, x, ctx, ctx_mask, bias=None, pair=None):
        B, N, D = x.shape; K = ctx.shape[1]; h = self.h
        q = self.q(x).view(B, N, h, D // h).transpose(1, 2)
        k = self.k(ctx).view(B, K, h, D // h).transpose(1, 2)
        v = self.v(ctx).view(B, K, h, D // h).transpose(1, 2)
        if bias is not None and self.xb and pair is not None:
            sc = self.sim_scale[None, :, None] + (self.type_scale(pair["type"]) + self.rec_scale(pair["rec"])).transpose(1, 2)   # [B, h, K]
            cs = (self.cat_type(pair["type"]) + self.cat_rec(pair["rec"])).transpose(1, 2)
            am = bias[:, None] * sc[:, :, None, :].to(bias.dtype) + pair["same"][:, None] * cs[:, :, None, :].to(bias.dtype)
            am = am.masked_fill(~ctx_mask[:, None, None, :], float("-inf")).to(q.dtype)
        elif bias is not None and hasattr(self, "sim_scale"):
            am = bias[:, None] * self.sim_scale[None, :, None, None]
            am = am.masked_fill(~ctx_mask[:, None, None, :], float("-inf")).to(q.dtype)
        else:
            am = ctx_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=self.p if self.training else 0.0)
        out = out * torch.sigmoid(self.gate(x)).view(B, N, h, D // h).transpose(1, 2)
        return self.o(out.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, heads, dropout, ffn, sim_bias=False, cross=False, xb=False):
        super().__init__()
        self.nq = nn.LayerNorm(d)
        self.nc = nn.LayerNorm(d) if cross else None
        self.att = GatedAttention(d, heads, dropout, sim_bias, xb)
        self.nf = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, ctx_mask, ctx=None, bias=None, pair=None):
        q = self.nq(x)
        keys = q if ctx is None else self.nc(ctx)
        x = x + self.drop(self.att(q, keys, ctx_mask, bias, pair))
        return x + self.drop(self.ffn(self.nf(x)))


class GRUBlock(nn.Module):
    """History encoder variant for pool diversity: a bidirectional GRU over [user, history] instead of self-attention."""

    def __init__(self, d, dropout, ffn):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.nf = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        lengths = mask.sum(1).clamp_min(1).cpu()
        with torch.autocast(x.device.type, enabled=False):
            packed = nn.utils.rnn.pack_padded_sequence(self.n1(x).float(), lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        x = x + self.drop(out.to(x.dtype))
        return x + self.drop(self.ffn(self.nf(x)))


class Retrieval(nn.Module):
    """Top-k most similar history events of each candidate -> weighted summary (zero-init output)."""
    KD, NB = 64, 9

    def __init__(self, d, slots, dropout):
        super().__init__()
        self.slots = slots
        self.key = nn.Linear(EMB, self.KD, bias=False)
        self.sim_scale = nn.Parameter(torch.tensor(4.0))
        self.type_bias = nn.Embedding(N_TYPE, 1); nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.e_type, self.e_src, self.e_rec = nn.Embedding(N_TYPE, d), nn.Embedding(N_SRC, d), nn.Embedding(self.NB, d)
        self.d_in, self.d_out = nn.Linear(self.KD, 128), nn.Linear(128, d, bias=False)
        self.drop, self.norm, self.out = nn.Dropout(dropout), nn.LayerNorm(d), nn.Linear(d, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.e_age = None

    def add_age(self, n_age, d):
        self.e_age = nn.Embedding(n_age, d); nn.init.zeros_(self.e_age.weight)

    def forward(self, cand, hist, hhas, htype, hsrc, cos, cnoemb, same=None, hage=None):
        B, M, _ = cand.shape; K = hist.shape[1]; S = min(self.slots, K)
        top, slot = cos.float().masked_fill(~hhas[:, None, :], -2.0).topk(S, -1)
        valid = (top > -1.5) & ~cnoemb[..., None]
        ck, hk = self.key(cand), self.key(hist)
        flat = (slot + (torch.arange(B, device=cand.device) * K)[:, None, None]).reshape(-1)
        diff = ck[:, :, None, :] - hk.reshape(B * K, -1)[flat].view(B, M, S, -1)
        nt = htype.reshape(-1)[flat].view(B, M, S)
        ns = hsrc.reshape(-1)[flat].view(B, M, S)
        bucket = torch.floor(torch.log2(1.0 + slot.float())).long().clamp_max(self.NB - 1)
        with torch.autocast(cand.device.type, enabled=False):
            logit = -(diff.float() ** 2).sum(-1) + self.sim_scale * top + self.type_bias(nt).squeeze(-1)
            logit = torch.cat([self.sink.expand(B, M, 1), logit.masked_fill(~valid, float("-inf"))], -1)
            wgt = torch.softmax(logit, -1)
        val = self.e_type(nt) + self.e_src(ns) + self.e_rec(bucket) + self.d_out(self.drop(F.relu(self.d_in(diff))))
        if self.e_age is not None and hage is not None:
            val = val + self.e_age(hage.reshape(-1)[flat].view(B, M, S))
        val = self.norm(val)
        return self.out((wgt[..., 1:, None].to(val.dtype) * val).sum(2))


class Retrieval2(nn.Module):
    """z2 / ret_heads: R learned metrics over the top-k (raw cosine) history events of a candidate. Each metric has its own key
    space, similarity scale, type / recency / same-category biases and sink; the values are shared. Output: the R weighted
    summaries and 2R match-strength scalars (1 - sink weight, largest weight) through a zero-initialised projection."""
    KD, NB = 32, 9

    def __init__(self, d, slots, dropout, R, n_age=0):
        super().__init__()
        self.slots, self.R = slots, R
        self.key = nn.Linear(EMB, R * self.KD, bias=False)
        self.sim_scale = nn.Parameter(torch.full((R,), 4.0))
        self.type_bias, self.rec_bias = nn.Embedding(N_TYPE, R), nn.Embedding(self.NB, R)
        nn.init.zeros_(self.type_bias.weight); nn.init.zeros_(self.rec_bias.weight)
        self.cat_bias = nn.Parameter(torch.zeros(R))
        self.sink = nn.Parameter(torch.zeros(R))
        self.e_type, self.e_src, self.e_rec = nn.Embedding(N_TYPE, d), nn.Embedding(N_SRC, d), nn.Embedding(self.NB, d)
        self.e_age = nn.Embedding(n_age, d) if n_age else None
        if n_age:
            nn.init.zeros_(self.e_age.weight)
        self.d_in, self.d_out = nn.Linear(R * self.KD, 128), nn.Linear(128, d, bias=False)
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(d)
        self.out = nn.Linear(R * d + 2 * R, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, cand, hist, hhas, htype, hsrc, cos, cnoemb, same=None, hage=None):
        B, M, _ = cand.shape; K = hist.shape[1]; S = min(self.slots, K); R = self.R
        top, slot = cos.float().masked_fill(~hhas[:, None, :], -2.0).topk(S, -1)
        valid = (top > -1.5) & ~cnoemb[..., None]
        ck, hk = self.key(cand), self.key(hist)
        flat = (slot + (torch.arange(B, device=cand.device) * K)[:, None, None]).reshape(-1)
        diff = ck[:, :, None, :] - hk.reshape(B * K, -1)[flat].view(B, M, S, -1)
        nt = htype.reshape(-1)[flat].view(B, M, S)
        ns = hsrc.reshape(-1)[flat].view(B, M, S)
        bucket = torch.floor(torch.log2(1.0 + slot.float())).long().clamp_max(self.NB - 1)
        with torch.autocast(cand.device.type, enabled=False):
            d2 = (diff.float().view(B, M, S, R, self.KD) ** 2).sum(-1)                                   # [B, M, S, R]
            logit = -d2 + self.sim_scale * top[..., None] + self.type_bias(nt) + self.rec_bias(bucket)
            if same is not None:
                logit = logit + self.cat_bias * same.gather(2, slot).float()[..., None]
            logit = torch.cat([self.sink.expand(B, M, 1, R), logit.masked_fill(~valid[..., None], float("-inf"))], 2)
            wgt = torch.softmax(logit, 2)                                                                # [B, M, S + 1, R]
            strength = torch.cat([1.0 - wgt[:, :, 0], wgt[:, :, 1:].max(2).values], -1)                  # [B, M, 2R]
        val = self.e_type(nt) + self.e_src(ns) + self.e_rec(bucket) + self.d_out(self.drop(F.relu(self.d_in(diff))))
        if self.e_age is not None and hage is not None:
            val = val + self.e_age(hage.reshape(-1)[flat].view(B, M, S))
        val = self.norm(val)
        summ = torch.einsum("bmsr,bmsd->bmrd", wgt[:, :, 1:].to(val.dtype), val).reshape(B, M, -1)
        return self.out(torch.cat([summ, strength.to(val.dtype)], -1))


def _head(d):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


class Ranker(nn.Module):
    """cfg: d, heads, hist_layers, blocks, ffn, dropout, slots, n_inputs, ranked (list), raw (list|None),
    n_extras (fine-tune-only inputs, 0 in the train stage)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        d = cfg["d"]; drop = cfg.get("dropout", 0.1); heads = cfg.get("heads", 4); ffn = cfg.get("ffn", 2)
        n_in = cfg.get("n_inputs", 0)
        self.ranked = list(cfg.get("ranked", []))
        self.raw = cfg.get("raw")
        n_raw = n_in if self.raw is None else len(self.raw)
        self.ctx = bool(cfg.get("ctx", False))
        self.grp = bool(cfg.get("grp", False))
        # z2 flags: hx = stitched history (older events recovered from earlier snapshots of the user; needs the flat_hx data),
        # xb = pair-aware attention prior, ret_heads = several retrieval metrics, max_hist = history window of the model
        self.hx = bool(cfg.get("hx", False))
        self.age = self.hx or bool(cfg.get("age", False))      # age embedding of recovered events without the hx columns (merged layout)
        self.xb = bool(cfg.get("xb", False))
        self.max_hist = int(cfg.get("max_hist", MAX_HIST))
        nd = N_COMPUTED + (N_CTX if self.ctx else 0) + (N_GRP if self.grp else 0) + (N_HX if self.hx else 0) + n_raw \
            + 2 * len(self.ranked)
        self.nd = nd
        self.register_buffer("dmean", torch.zeros(nd)); self.register_buffer("dstd", torch.ones(nd))
        self.cat = nn.Embedding(N_CAT, d)
        self.c_content = nn.Linear(2 * EMB, d)
        self.c_missing = nn.Parameter(torch.zeros(d))
        self.dense_mlp = nn.Sequential(nn.Linear(nd, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.c_norm = nn.LayerNorm(d)
        n_age = N_AGE if self.age else 0
        if cfg.get("ret_heads", 1) > 1:
            self.retrieval = Retrieval2(d, cfg.get("slots", 16), drop, cfg["ret_heads"], n_age)
        else:
            self.retrieval = Retrieval(d, cfg.get("slots", 16), drop)
            if n_age:
                self.retrieval.add_age(n_age, d)
        self.domain = nn.Embedding(3, d); nn.init.normal_(self.domain.weight, std=0.02)
        self.infer_domain = 1
        self.u_content, self.h_content = nn.Linear(EMB, d), nn.Linear(EMB, d)
        self.h_missing = nn.Parameter(torch.zeros(d))
        self.e_type, self.e_src, self.e_rec = nn.Embedding(N_TYPE, d), nn.Embedding(N_SRC, d), nn.Embedding(self.max_hist, d)
        self.e_age = None
        if self.age:
            self.e_age = nn.Embedding(N_AGE, d); nn.init.zeros_(self.e_age.weight)
        self.h_norm = nn.LayerNorm(d)
        if cfg.get("hist_enc", "attn") == "gru":
            self.hist_enc = nn.ModuleList(GRUBlock(d, drop, ffn) for _ in range(cfg.get("hist_layers", 1)))
        else:
            self.hist_enc = nn.ModuleList(Block(d, heads, drop, ffn) for _ in range(cfg.get("hist_layers", 1)))
        nb = cfg.get("blocks", 2)
        self.cross = nn.ModuleList(Block(d, heads, drop, ffn, sim_bias=True, cross=True, xb=self.xb) for _ in range(nb))
        self.sets = nn.ModuleList(Block(d, heads, drop, ffn) for _ in range(nb))
        self.head, self.pos_head = _head(d), _head(d)
        # optional third head: will the item's f5 (real-time click statistic) be higher at its next observation?
        self.f5_head = _head(d) if cfg.get("f5_head", False) else None
        self.wide = nn.Linear(nd, 1)
        # TASK07: optional auxiliary cloze task on the history (aux_p = share of history events whose item is hidden from the
        # history encoder and has to be recovered among the other hidden items of the batch); training mode only
        self.aux_p = float(cfg.get("aux_p", 0.0)); self.aux_loss = None
        if self.aux_p > 0:
            self.h_mask_tok = nn.Parameter(torch.zeros(d)); self.aux_proj = nn.Linear(d, EMB)
        self.ft_mlp = None
        if cfg.get("n_extras", 0):
            self.add_extras(cfg["n_extras"])

    def add_extras(self, n):
        d = self.cfg["d"]
        self.cfg["n_extras"] = n
        self.ft_mlp = nn.Sequential(nn.Linear(n, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        nn.init.zeros_(self.ft_mlp[2].weight); nn.init.zeros_(self.ft_mlp[2].bias)
        self.ft_mlp.to(self.domain.weight.device)

    def use_val_domain(self):
        with torch.no_grad():
            self.domain.weight[2] = self.domain.weight[1]
        self.infer_domain = 2

    def dense(self, b):
        return dense_block(b, self.ranked, self.raw, self.ctx, self.grp, self.hx)

    def set_dense_stats(self, mean, std):
        self.dmean.copy_(mean); self.dstd.copy_(std.clamp_min(1e-3))

    def forward(self, b, dense=None, with_pos=False):
        if dense is None:
            dense = self.dense(b)
        dense = ((dense - self.dmean) / self.dstd).clamp(-6, 6)
        cand, user = b["cunit"], b["uunit"]
        tok = self.c_content(torch.cat([cand, cand * user[:, None, :]], -1)) + self.cat(b["ccat"]) \
            + self.dense_mlp(dense) + b["cnoemb"][..., None].float() * self.c_missing
        tok = self.c_norm(tok)
        mix = b["dmix"]
        if mix is None:
            mix = F.one_hot(torch.full((cand.shape[0],), self.infer_domain, device=cand.device), 3).float()
        dom = (mix.float() @ self.domain.weight)[:, None, :]
        tok = tok + dom
        if self.ft_mlp is not None:
            tok = tok + self.ft_mlp(b["extras"])
        # context = [user, history]
        hist = b["hunit"]; Bn, K = hist.shape[:2]
        hc = self.h_content(hist) + self.cat(b["hcat"])
        am = None
        if self.training and self.aux_p > 0:
            am = (torch.rand(Bn, K, device=hist.device) < self.aux_p) & b["hhas"] & b["hmask"]
            hc = torch.where(am[..., None], self.h_mask_tok.to(hc.dtype).expand_as(hc), hc)
        h = hc + self.e_type(b["htype"]) + self.e_src(b["hsrc"]) \
            + self.e_rec(torch.arange(K, device=hist.device))[None] + (~b["hhas"])[..., None].float() * self.h_missing
        hage = b.get("hage") if self.age else None
        if hage is not None:
            h = h + self.e_age(hage)
        ctx = torch.cat([self.u_content(user)[:, None, :], self.h_norm(h)], 1)
        cmask = torch.cat([torch.ones(Bn, 1, dtype=torch.bool, device=hist.device), b["hmask"]], 1)
        for blk in self.hist_enc:
            ctx = blk(ctx, cmask)
        self.aux_loss = None
        if am is not None and bool(am.any()):
            with torch.autocast(tok.device.type, enabled=False):
                pr = F.normalize(self.aux_proj(ctx[:, 1:][am].float()), dim=-1); tg = hist[am].float()
                if len(pr) > 4096:
                    sel = torch.randperm(len(pr), device=pr.device)[:4096]; pr, tg = pr[sel], tg[sel]
                self.aux_loss = F.cross_entropy(pr @ tg.T / 0.07, torch.arange(len(pr), device=pr.device))
        cos = torch.einsum("bmd,bkd->bmk", cand, hist) * b["hhas"][:, None, :]
        same = pair = None
        if self.xb or isinstance(self.retrieval, Retrieval2):
            same = (b["ccat"][:, :, None] == b["hcat"][:, None, :]) & b["hmask"][:, None, :]                 # [B, M, K]
        tok = tok + self.retrieval(cand, hist, b["hhas"], b["htype"], b["hsrc"], cos, b["cnoemb"], same, hage)
        prior = torch.cat([torch.einsum("bmd,bd->bm", cand, user)[..., None], cos], -1)
        if self.xb:
            rec = 1 + torch.floor(torch.log2(1.0 + torch.arange(K, device=hist.device).float())).long().clamp_max(XB_REC - 2)
            zero = torch.zeros(Bn, 1, dtype=torch.long, device=hist.device)
            pair = dict(type=torch.cat([zero, b["htype"]], 1), rec=torch.cat([zero, rec[None].expand(Bn, -1)], 1),
                        same=torch.cat([torch.zeros_like(same[:, :, :1]), same], -1).to(prior.dtype))
        for cr, st in zip(self.cross, self.sets):
            tok = cr(tok, cmask, ctx, prior, pair)
            tok = st(tok, b["cmask"])
        tok = tok + dom
        with torch.autocast(tok.device.type, enabled=False):
            score = self.head(tok.float()).squeeze(-1) + self.wide(dense.float()).squeeze(-1)
        if with_pos:
            if self.f5_head is not None:
                return score.float(), self.pos_head(tok).squeeze(-1).float(), self.f5_head(tok).squeeze(-1).float()
            return score.float(), self.pos_head(tok).squeeze(-1).float()
        return score.float()


# ------------------------------------------------------------------ losses
def listwise_loss(scores, target, mask, denom, feed_w=None):
    """Softmax CE of each feed toward target/target.sum(); sum over feeds / denom (equal weight per feed,
    or feed_w per feed when given)."""
    logp = torch.log_softmax(scores.masked_fill(~mask, PAD_LOGIT), 1)
    mass = target.sum(1)
    per = -(target * logp).sum(1) / mass.clamp_min(1e-6)
    w = (mass > 0).float() if feed_w is None else (mass > 0).float() * feed_w
    return (per * w).sum() / denom


def distill_target(clicks, teacher, mask, w):
    t = torch.softmax(teacher.masked_fill(~mask, PAD_LOGIT), 1) * mask
    n = clicks.sum(1, keepdim=True)
    return (1 - w) * clicks / n.clamp_min(1) + w * t * (n > 0)


def order_loss(pos_scores, pos, mask, feed_w, temp):
    tgt = torch.softmax((-pos.float() / temp).masked_fill(~mask, PAD_LOGIT), 1) * mask
    logp = torch.log_softmax(pos_scores.masked_fill(~mask, PAD_LOGIT), 1)
    per = -(tgt * logp).sum(1)
    return (per * feed_w).sum() / feed_w.sum().clamp_min(1e-6)


@torch.no_grad()
def predict(model, split, feed_ids=None, max_cands=65536, max_feeds=1024):
    was = model.training
    model.eval()
    out = torch.zeros(split.n_cands, dtype=torch.float32, device=split.device)
    for feeds in split.plan(feed_ids, max_cands, max_feeds):
        b = split.gather(feeds)
        dense = model.dense(b)  # float32, as in training
        with torch.autocast(split.device.type, dtype=torch.bfloat16):
            s = model(b, dense)
        out[b["crow"][b["cmask"]]] = s[b["cmask"]].float()
    model.train(was)
    return out.cpu().numpy()
