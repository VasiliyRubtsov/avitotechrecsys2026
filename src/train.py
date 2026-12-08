#!/usr/bin/env python3
"""Train one ranker member on the train split (agent D).

  python src/train.py configs/<recipe>.json --name NAME --seed S [--set key=value ...]

Recipe keys (JSON): model{d,heads,blocks,...}, inputs[{name,scale,rank,raw}], teacher (path to npy of
train-candidate logits) + teacher_w, pos_w/pos_w_end/pos_temp, epochs, lr, wd, warmup, cooldown,
explore_p, max_cands, max_feeds, holdout (n feeds), select_from, eval_every, host_inputs, ckpt_every.
Outputs in $AVITO_RUNS/<name>/: log.txt, state.pt (resume), final.pt, pred_val.npy, pred_test.npy.
"""
import argparse, copy, json, math, os, sys, time
import shutil

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Split, ndcg, shared_matrix
from model import Ranker, distill_target, listwise_loss, order_loss, predict

RUNS = os.environ.get("AVITO_RUNS", "/root/work/runs")
EXPLORE = os.environ.get("AVITO_EXPLORE", "/root/work/explore/p_random.npy")
DEFAULTS = dict(model=dict(d=128), inputs=[], teacher=None, teacher_w=0.0, pos_w=0.5, pos_w_end=0.1, pos_temp=10.0,
                epochs=10, lr=2e-3, wd=0.02, warmup=500, cooldown=0.2, explore_p=0.02, max_cands=32768,
                max_feeds=512, holdout=0, select_from=12000, eval_every=2500, host_inputs=False,
                ckpt_every=5000, final_lr=0.03, max_steps=0, val_mix=0.0, val_fold=-1, val_folds=5, train_days=[], holdout_days=[],
                fm_p=0.0, fm_teacher=None, fm_keep=0.5, fm_hist=0.5, f5_w=0.0, teacher_scale=1.0, drop_terminal=False, rand_w=1.0,
                keep_states=[], aux_w=0.0, init_from=None, threads=4)


def lr_at(step, total, c, cd_start):
    if step < c["warmup"]:
        return c["lr"] * (step + 1) / c["warmup"]
    if step < cd_start:
        return c["lr"]
    prog = (step - cd_start) / max(1, total - cd_start)
    return c["lr"] * (c["final_lr"] + (1 - c["final_lr"]) * (1 - math.sqrt(prog)))


CAND_KEYS = ("crow", "cemb", "cunit", "cnoemb", "ccat", "cnum", "inputs", "target", "pos", "teacher", "extras")


@torch.no_grad()
def make_variant(b, keep_lo, hist_lo):
    """Function matching: a random sub-feed (each feed keeps a random share of its candidates, at least 5) with a
    cropped history (the newest share of the events). Everything computed per batch (dense block, feed context)
    then describes the variant itself."""
    v = dict(b)
    mask = b["cmask"]; B, M = mask.shape; dev = mask.device
    rho = torch.empty(B, 1, device=dev).uniform_(keep_lo, 1.0)
    keep = (torch.rand(B, M, device=dev) < rho) & mask
    few = keep.sum(1) < 5
    keep[few] = mask[few]
    n = keep.sum(1)
    order = (~keep).to(torch.uint8).argsort(dim=1, stable=True)
    W = int(-(-int(n.max()) // 16) * 16)
    order = order[:, :W]
    for k in CAND_KEYS:
        x = b[k]
        if x is None:
            continue
        idx = order if x.dim() == 2 else order[..., None].expand(-1, -1, x.shape[-1])
        v[k] = x.gather(1, idx)
    v["cmask"] = torch.arange(W, device=dev)[None] < n[:, None]
    v["size"] = n
    if v["target"] is not None:
        v["target"] = v["target"] * v["cmask"]
    hl = b["hlen"]
    L = torch.ceil(hl.float() * torch.empty(B, device=dev).uniform_(hist_lo, 1.0)).long().clamp_min(torch.minimum(hl, torch.ones_like(hl)))
    hm = torch.arange(b["hmask"].shape[1], device=dev)[None] < L[:, None]
    v["hmask"] = b["hmask"] & hm; v["hhas"] = b["hhas"] & hm
    v["hunit"] = b["hunit"] * v["hhas"][..., None]
    v["hlen"] = L
    return v


def build_opt(model, lr, wd):
    muon_names = {f"{n}.weight" for n, m in model.named_modules()
                  if isinstance(m, torch.nn.Linear) and min(m.weight.shape) > 1}
    rest = [(n, p) for n, p in model.named_parameters() if n not in muon_names]
    adamw = torch.optim.AdamW([{"params": [p for _, p in rest if p.ndim >= 2], "weight_decay": wd},
                               {"params": [p for _, p in rest if p.ndim < 2], "weight_decay": 0.0}],
                              lr=lr, betas=(0.9, 0.98))
    muon = torch.optim.Muon([p for n, p in model.named_parameters() if n in muon_names], lr=lr, weight_decay=wd,
                            momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw")
    return [adamw, muon]


def load_explore(sizes):
    if not os.path.exists(EXPLORE):
        return np.zeros(len(sizes), np.float32)
    p = np.nan_to_num(np.load(EXPLORE).astype(np.float32), nan=0.0)
    p[sizes < 50] = 0.0
    return p


def view_of(inputs):
    return dict(n_inputs=len(inputs), ranked=[i for i, s in enumerate(inputs) if s.get("rank")],
                raw=[i for i, s in enumerate(inputs) if s.get("raw", True)])


def dense_layout(ctx, grp, inputs):
    """z1: names of the dense-block columns in the order model.dense_block builds them (for warm starts with other inputs)."""
    from model import N_COMPUTED, N_CTX, N_GRP
    key = lambda q: f"{q['name']}|{q.get('scale', 'clip10')}"
    names = [f"c{i}" for i in range(N_COMPUTED)] + ([f"x{i}" for i in range(N_CTX)] if ctx else []) \
        + ([f"g{i}" for i in range(N_GRP)] if grp else [])
    names += ["raw|" + key(q) for q in inputs if q.get("raw", True)]
    for q in inputs:
        if q.get("rank"):
            names += ["rk|" + key(q), "z|" + key(q)]
    return names


def warm_start(model, ck, inputs, log):
    """z1: start from a trained member whose inputs are a subset of this recipe's inputs. Columns the checkpoint knows keep
    their weights and their standardisation; new columns start with zero weights (the function is unchanged at step 0)."""
    lo = dense_layout(ck["cfg"].get("ctx", False), ck["cfg"].get("grp", False), ck["recipe"]["inputs"])
    ln = dense_layout(model.ctx, model.grp, inputs)
    assert len(set(lo)) == len(lo) and len(set(ln)) == len(ln) == model.nd
    pos = {n: i for i, n in enumerate(ln)}
    missing = [n for n in lo if n not in pos]
    assert not missing, f"columns of the checkpoint absent from the recipe: {missing}"
    idx = torch.tensor([pos[n] for n in lo], device=model.dmean.device)
    sd = model.state_dict()
    for k, v in ck["model"].items():
        v = v.to(sd[k].device)
        if k in ("dense_mlp.0.weight", "wide.weight"):
            w = torch.zeros_like(sd[k]); w[:, idx] = v.to(w.dtype); sd[k] = w
        elif k in ("dmean", "dstd"):
            w = sd[k].clone(); w[idx] = v.to(w.dtype); sd[k] = w
        else:
            assert sd[k].shape == v.shape, k
            sd[k] = v
    model.load_state_dict(sd)
    log(f"warm start from {ck.get('name')} (val {ck.get('val')}): {len(lo)} known dense columns, {len(ln) - len(lo)} new (zero weights)")


class A:  # one job; an optional third field of a --jobs entry is a recipe file that replaces the common one
    def __init__(self, name, seed, device, recipe=None):
        self.name, self.seed, self.device, self.recipe = name, seed, device, recipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe"); ap.add_argument("--name"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", nargs="*", default=[], help="name:seed ... -> several members share one GPU copy of the data")
    ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    c = copy.deepcopy(DEFAULTS); c.update(json.load(open(a.recipe)))
    for kv in a.set:
        k, v = kv.split("=", 1); c[k] = json.loads(v)
    jobs = [A(j.split(":")[0], int(j.split(":")[1]), a.device, (j.split(":") + [None])[2]) for j in a.jobs] \
        or [A(a.name, a.seed, a.device)]
    for j in jobs:
        if j.recipe:
            cj = copy.deepcopy(DEFAULTS); cj.update(json.load(open(j.recipe)))
            for kv in a.set:
                k, v = kv.split("=", 1); cj[k] = json.loads(v)
            j.recipe = cj
    jobs = [j for j in jobs if not os.path.exists(f"{RUNS}/{j.name}/final.pt")]
    if not jobs:
        sys.exit("all jobs already have final.pt")
    if len(jobs) == 1:
        return run_job(c, jobs[0])
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    dev = torch.device(a.device)
    # The parent holds the GPU tensors of train/val; children map the same memory (CUDA IPC).
    # The big ``inputs`` matrix of train stays in host memory (one shared copy for jobs with the same columns, see below).
    train = Split("train", (), dev); val = Split("val", c["inputs"], dev)
    shared_t = None
    if c["teacher"]:
        # z1: the teacher column stays in host memory, one copy for all jobs: two width-192 students with the shared data fill
        # a 32 GB card to the last 0.03 GiB, and a job with 100+ input columns died at start with the column on the card.
        t = np.load(c["teacher"]); assert t.shape == (train.n_cands,)
        buf, tpath = shared_matrix((train.n_cands, 1)); buf[:, 0] = torch.from_numpy(t.astype(np.float16))
        shared_t = (c["teacher"], tpath); del t, buf
    torch.cuda.empty_cache()
    print(f"[parent] splits on gpu: {torch.cuda.memory_allocated(dev)/2**30:.1f} GiB; spawning {len(jobs)} jobs", flush=True)
    # Children get a less fragmenting allocator (the parent must keep the default one: expandable segments cannot
    # be exported through CUDA IPC). Two width-192 students + the shared data then fit into 32 GB.
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # z1: jobs that read the same columns as the main recipe share ONE host copy of the train inputs (filled here once).
    shared = None
    if c["inputs"] and sum(not j.recipe or data_of(j.recipe["inputs"]) == data_of(c["inputs"]) for j in jobs) > 1:
        t0 = time.time(); buf, shared = shared_matrix((train.n_cands, len(c["inputs"]))); train.fill_inputs(buf, c["inputs"])
        print(f"[parent] shared train inputs {tuple(buf.shape)}: {buf.numel() * 2 / 2**30:.1f} GiB in {time.time() - t0:.0f}s", flush=True)
    procs = [mp.Process(target=run_job, args=(c, j, train, val, shared, shared_t)) for j in jobs]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print("[parent] exit codes", [p.exitcode for p in procs], flush=True)


def data_of(inp):      # z1: the columns a recipe loads, whatever the model reads of them (raw / rank flags)
    return [{k: v for k, v in q.items() if k not in ("raw", "rank")} for q in inp]


def run_job(c, a, train=None, val=None, shared=None, shared_t=None):
    if getattr(a, "recipe", None):
        if val is not None and data_of(a.recipe["inputs"]) != data_of(c["inputs"]):
            shared = None
            # z1: other columns -> only the inputs matrix of val is loaded again (0.1-0.2 GiB); a second full copy of the
            # val split (0.5 GiB) does not fit next to two width-192 students on a 32 GB card. Recipes that differ only in
            # which columns the model reads (raw / rank flags) share the matrix as it is.
            val.attach_inputs(a.recipe["inputs"])
        c = a.recipe
    out = f"{RUNS}/{a.name}"; os.makedirs(out, exist_ok=True)
    logf = open(f"{out}/log.txt", "a")

    def log(m):
        print(f"[{a.name}] {m}", flush=True); logf.write(m + "\n"); logf.flush()

    log(f"==== {time.ctime()} name={a.name} seed={a.seed} cfg={json.dumps(c)}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(c.get("threads", 4)))
    dev = torch.device(a.device)
    t0 = time.time()
    if train is None:
        train = Split("train", c["inputs"], dev, host_inputs=c["host_inputs"])
        val = Split("val", c["inputs"], dev)
    else:
        train.attach_inputs(c["inputs"], host=True, shared=shared)
        if shared_t and c["teacher"] == shared_t[0]:
            train.teacher = shared_matrix((train.n_cands, 1), shared_t[1])[0][:, 0]
    log(f"[data] train {train.n_feeds:,} feeds {train.n_cands:,} cands; val {val.n_feeds:,}; load {time.time()-t0:.0f}s; "
        f"gpu {torch.cuda.memory_allocated(dev)/2**30:.1f} GiB")
    expl = load_explore(train.sizes)
    feeds = np.arange(train.n_feeds)
    hold = hold_rows = None
    day = (train.timestamp.astype(np.int64) + 3 * 3600) // 86400          # Moscow calendar day number
    if c["holdout_days"]:
        # TASK06: hold out EVERY random-order feed of the days [lo, hi] (and save its scores at the end: pred_hold.npy)
        hold = np.where((expl > 0.5) & (train.sizes >= 50) & (day >= c["holdout_days"][0]) & (day <= c["holdout_days"][1]))[0]
        feeds = np.setdiff1d(feeds, hold)
        hold_rows = np.concatenate([np.arange(o, o + m) for o, m in zip(train.cand_off[hold], train.sizes[hold])])
    elif c["holdout"]:
        elig = np.where((expl > 0.9) & (train.sizes >= 50))[0]
        hold = np.sort(np.random.default_rng(12345).choice(elig, min(c["holdout"], len(elig)), replace=False))
        feeds = np.setdiff1d(feeds, hold)
        hold_rows = np.concatenate([np.arange(o, o + m) for o, m in zip(train.cand_off[hold], train.sizes[hold])])
    if c["train_days"]:                                                    # TASK06: train only on the days of the ranges [[lo, hi], ...]
        okd = np.zeros(train.n_feeds, bool)
        for lo, hi in c["train_days"]:
            okd |= (day >= lo) & (day <= hi)
        feeds = feeds[okd[feeds]]
    rng = np.random.default_rng(a.seed)
    epochs = [train.plan(feeds, c["max_cands"], c["max_feeds"], rng) for _ in range(math.ceil(c["epochs"]))]
    total = int(len(epochs[0]) * c["epochs"])
    plan = [b for e in epochs for b in e][:total]
    if c["max_steps"]:
        total = min(total, c["max_steps"]); plan = plan[:total]
    cd_start = int(round((1 - c["cooldown"]) * total))
    pool = feeds[expl[feeds] > 0.5]
    log(f"feeds {len(feeds):,} holdout {0 if hold is None else len(hold)} steps/epoch {len(epochs[0])} total {total} "
        f"cooldown from {cd_start}; explore mean {expl.mean():.4f} pool {len(pool):,}")
    vfeeds = None
    if c["val_mix"] > 0:
        # TASK04 "train + val from scratch": with probability val_mix a step takes a batch of val feeds instead of a train
        # batch (click loss only: val has no teacher scores and no display positions; domain = the inference domain).
        # val_fold >= 0 leaves that user-grouped fold out (the folds of finetune.py / cb_train.py) -> out-of-fold scores.
        from sklearn.model_selection import GroupKFold
        g = val.user_ids.astype(np.int64); g = np.where(g == 0, -1 - np.arange(len(g)), g)
        vfeeds = np.arange(val.n_feeds)
        if c["val_fold"] >= 0:
            vfeeds = list(GroupKFold(n_splits=c["val_folds"]).split(vfeeds, groups=g))[c["val_fold"]][0]
        vrng = np.random.default_rng(a.seed + 3); vplan, vpos, vused = [], 0, 0
        log(f"val mix: p {c['val_mix']} per step, {len(vfeeds):,} val feeds in training (held-out fold {c['val_fold']})")

    mcfg = dict(c["model"]); mcfg.update(view_of(c["inputs"]))
    aux_host = None
    if c["f5_w"] > 0:      # auxiliary target per train candidate: 0 = no later observation, 1 = f5 not higher, 2 = f5 higher
        from data import feat
        has = feat("train", "tj_nx_has") > 0; up = feat("train", "tj_nx_d") > 0
        aux_host = torch.from_numpy((has.astype(np.int8) + (has & up).astype(np.int8)))
        mcfg["f5_head"] = True
        log(f"f5 auxiliary target: later observation for {has.mean():.3f} of train candidates, up-moves {(has & up).sum() / max(has.sum(), 1):.3f}")
    model = Ranker(mcfg).to(dev)
    # dense statistics on ~40 shuffled batches
    srng = np.random.default_rng(0); tot = tot2 = 0; n = 0
    for fb in train.plan(feeds, c["max_cands"], c["max_feeds"], srng)[:40]:
        b = train.gather(fb); r = model.dense(b)[b["cmask"]].double()
        tot = tot + r.sum(0); tot2 = tot2 + (r ** 2).sum(0); n += r.shape[0]
    mean = tot / n
    model.set_dense_stats(mean.float(), (tot2 / n - mean ** 2).clamp_min(0).sqrt().float())
    if c["init_from"]:      # z1: warm start (after the statistics: known columns take the checkpoint's own)
        warm_start(model, torch.load(c["init_from"], map_location=dev, weights_only=False), c["inputs"], log)
    pt = torch.from_numpy(expl).to(dev)
    train.dmix = torch.stack([1 - pt, pt, torch.zeros_like(pt)], 1)
    if c["teacher"] and train.teacher is None:
        t = np.load(c["teacher"]); assert t.shape == (train.n_cands,)
        train.teacher = torch.from_numpy(t.astype(np.float16)).to(dev)
    fm_model = None
    if c["fm_p"] > 0:
        ck = torch.load(c["fm_teacher"], map_location=dev, weights_only=False)
        assert ck["recipe"]["inputs"] == c["inputs"], "the online teacher must read the same inputs"
        fm_model = Ranker(ck["cfg"]).to(dev); fm_model.load_state_dict(ck["model"]); fm_model.eval()
        for q in fm_model.parameters():
            q.requires_grad_(False)
        frng = np.random.default_rng(a.seed + 7)
    opts = build_opt(model, c["lr"], c["wd"])
    log(f"params {sum(p.numel() for p in model.parameters()):,} dense cols {model.nd} "
        f"gpu {torch.cuda.memory_allocated(dev)/2**30:.1f} GiB")

    erng = np.random.default_rng(a.seed + 1)
    eplan, epos, eused = [], 0, 0
    start, best, best_state, kept = 0, -math.inf, None, total
    if os.path.exists(f"{out}/state.pt"):
        st = torch.load(f"{out}/state.pt", map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        for o, s in zip(opts, st["opts"]):
            o.load_state_dict(s)
        start, best, best_state, kept = st["step"], st["best"], st["best_state"], st["kept"]
        erng = np.random.default_rng(a.seed + 1 + start)
        if vfeeds is not None:
            vrng = np.random.default_rng(a.seed + 3 + start)
        log(f"resumed from step {start}")

    def evaluate():   # training-size batches: the evaluation must not need more GPU memory than a training step
        vs = predict(model, val, None, c["max_cands"], c["max_feeds"])
        v = ndcg(vs, val.targets, val.sizes)
        h = float("nan")
        if hold is not None:
            hs = predict(model, train, hold, c["max_cands"], c["max_feeds"])[hold_rows]
            h = ndcg(hs, train.targets[hold_rows], train.sizes[hold])
        return vs, v, h

    if c["init_from"] and start == 0:      # z1: the warm-started function must reproduce the checkpoint's validation score
        log(f"step 0 (warm start): val {evaluate()[1]:.5f}")
    lsum = ln = 0; t0 = time.time()
    model.train()
    for step in range(start, total):
        fb = plan[step]
        lr = lr_at(step, total, c, cd_start)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = lr
        posw = c["pos_w"]
        if step >= cd_start:
            left = (lr / c["lr"] - c["final_lr"]) / (1 - c["final_lr"])
            posw = c["pos_w_end"] + (c["pos_w"] - c["pos_w_end"]) * left
            if len(pool) and erng.random() < c["explore_p"]:
                if epos >= len(eplan):
                    eplan, epos = train.plan(pool, c["max_cands"], c["max_feeds"], erng), 0
                fb = eplan[epos]; epos += 1; eused += 1
        vb = None
        if vfeeds is not None and vrng.random() < c["val_mix"]:
            if vpos >= len(vplan):
                vplan, vpos = val.plan(vfeeds, c["max_cands"], c["max_feeds"], vrng), 0
            vb = val.gather(vplan[vpos]); vpos += 1; vused += 1
        if vb is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vsc = model(vb, model.dense(vb))
            loss = listwise_loss(vsc, vb["target"], vb["cmask"], c["max_feeds"])
        else:
            b = train.gather(fb, with_pos=True)
            variant = fm_model is not None and frng.random() < c["fm_p"]
            if variant:
                b = make_variant(b, c["fm_keep"], c["fm_hist"])
            dense = model.dense(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = model(b, dense, with_pos=True)
            s, ps = outs[0], outs[1]
            tgt = b["target"]
            if variant:       # the online teacher labels the variant it is shown; a feed that lost its click keeps the teacher part
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_on = fm_model(b, fm_model.dense(b))
                t = torch.softmax(t_on.float().masked_fill(~b["cmask"], -1e4), 1) * b["cmask"]
                nclk = tgt.sum(1, keepdim=True)
                w = c["teacher_w"] if c["teacher_w"] > 0 else 0.5
                tgt = torch.where(nclk > 0, (1 - w) * tgt / nclk.clamp_min(1) + w * t, t)
            lmask = b["cmask"]
            if c["drop_terminal"]:
                # A train feed ends at its last interaction, so in production-ordered feeds the last displayed candidate is a
                # positive ~15x more often than the rest for a reason unrelated to the item. Leave that candidate out of the
                # click / teacher loss of feeds not known to be random-order (the auxiliary order loss still sees it).
                pmax = b["pos"].masked_fill(~b["cmask"], -1).max(1, keepdim=True).values
                term = (b["pos"] == pmax) & (pt[b["feed"]] < 0.5)[:, None]
                lmask = b["cmask"] & ~term
                tgt = tgt * lmask
            if variant:
                pass
            elif b["teacher"] is not None and c["teacher_w"] > 0:
                tgt = distill_target(tgt, b["teacher"].float() * c["teacher_scale"], lmask, c["teacher_w"])
            fw = None
            if c["rand_w"] != 1.0:      # heavier loss weight for feeds detected as random-order (the regime of val/test); mean weight kept at 1
                fw = 1.0 + (c["rand_w"] - 1.0) * pt[b["feed"]]
                fw = fw / (1.0 + (c["rand_w"] - 1.0) * float(expl.mean()))
            loss = listwise_loss(s, tgt, lmask, c["max_feeds"], fw)
            if posw > 0:
                loss = loss + posw * order_loss(ps, b["pos"], b["cmask"], 1 - pt[b["feed"]], c["pos_temp"])
            if c["aux_w"] > 0 and model.aux_loss is not None:      # TASK07: cloze task on the history (model.aux_p)
                loss = loss + c["aux_w"] * model.aux_loss
            if aux_host is not None and not variant:
                code = aux_host[b["crow"].cpu()].to(dev, non_blocking=True)
                m = (code > 0) & b["cmask"]
                if m.any():
                    loss = loss + c["f5_w"] * torch.nn.functional.binary_cross_entropy_with_logits(outs[2][m], (code[m] == 2).float())
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        if step % 50 == 0:
            lsum += loss.item(); ln += 1
        if step == start + 200:
            log(f"step {step+1}: {(time.time()-t0)/201*1000:.0f} ms/step, peak gpu "
                f"{torch.cuda.max_memory_allocated(dev)/2**30:.1f} GiB")
        if (step + 1) % c["eval_every"] == 0 or step == total - 1:
            _, v, h = evaluate()
            log(f"step {step+1}/{total} loss {lsum/max(ln,1):.4f} val {v:.5f} holdout {h:.5f} lr {lr:.2e} "
                f"{(time.time()-t0)/60:.1f} min expl {eused}" + (f" valsteps {vused}" if vfeeds is not None else ""))
            lsum = ln = 0
            if hold is not None and step + 1 >= c["select_from"] and h > best:
                best, best_state, kept = h, copy.deepcopy(model.state_dict()), step + 1
        if (step + 1) % c["ckpt_every"] == 0 and step + 1 < total:
            torch.save(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts], step=step + 1,
                            best=best, best_state=best_state, kept=kept), f"{out}/state.pt.tmp")
            os.replace(f"{out}/state.pt.tmp", f"{out}/state.pt")
            if step + 1 in c["keep_states"]:     # branch points: copy as <other run>/state.pt and resume with fewer epochs
                shutil.copyfile(f"{out}/state.pt", f"{out}/state_{step + 1}.pt")
    if best_state is not None:
        model.load_state_dict(best_state)
    vs, v, h = evaluate()
    log(f"kept step {kept} val {v:.5f} holdout {h:.5f} train {(time.time()-t0)/60:.1f} min")
    torch.save(dict(model=model.state_dict(), cfg=mcfg, recipe=c, name=a.name, seed=a.seed, kept=kept, val=v,
                    holdout=h, infer_domain=model.infer_domain), f"{out}/final.pt")
    np.save(f"{out}/pred_val.npy", vs.astype(np.float32))
    if c["holdout_days"]:
        np.save(f"{out}/pred_hold.npy", predict(model, train, hold, c["max_cands"], c["max_feeds"])[hold_rows].astype(np.float32))
        np.save(f"{out}/hold_feeds.npy", hold)
    train = None; torch.cuda.empty_cache()
    test = Split("test", c["inputs"], dev)
    np.save(f"{out}/pred_test.npy", predict(model, test, None, c["max_cands"], c["max_feeds"]).astype(np.float32))
    if os.path.exists(f"{out}/state.pt"):
        os.remove(f"{out}/state.pt")
    log("done")


if __name__ == "__main__":
    main()
