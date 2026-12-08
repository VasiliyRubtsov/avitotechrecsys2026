"""Stage 2: causal "audience profile" of an item.  For every candidate row: statistics over EARLIER feeds (timestamp strictly smaller,
all splits) of OTHER users where the same item was a candidate; no labels, no future, no feeds of the same user (anonymous
user 0 is treated as different people).  Output: prep/<split>/extra_aud2.npy (float16, standardised on train)."""
import sys, json, time, numpy as np
sys.path.insert(0, "/root/kit"); import kit
SP = ["train", "val", "test"]; MISS = {"f1": 0.01786, "f2": 0.0, "f3": 0.01613}; t0 = time.time()
fe = {s: kit.read_feeds(s) for s in SP}; M = {s: fe[s]["M"].astype(np.int64) for s in SP}; N = {s: int(M[s].sum()) for s in SP}
off = np.cumsum([0] + [N[s] for s in SP]); tot = int(off[-1])
rep = lambda key, f=lambda a: a: np.concatenate([np.repeat(f(np.asarray(fe[s][key])), M[s]) for s in SP])
item = np.concatenate([np.asarray(kit.flat(s, "cand_item_id", mmap=True)) for s in SP]); _, inv = np.unique(item, return_inverse=True); del item; inv = inv.astype(np.int64)
ts = rep("timestamp").astype(np.int64); uid = rep("user_id").astype(np.int64)
# order A: by (item, ts); block = rows of one item with one timestamp; "before" = rows of the item preceding the block
oa = np.lexsort((ts, inv)); ia = inv[oa]; ta = ts[oa]
new_item = np.r_[True, ia[1:] != ia[:-1]]; new_blk = new_item | np.r_[True, ta[1:] != ta[:-1]]
idx = np.arange(tot); blk_start = np.maximum.accumulate(np.where(new_blk, idx, 0)); item_start = np.maximum.accumulate(np.where(new_item, idx, 0)); del ia, ta, new_blk, new_item
# order B: by (item, user, ts); own-user earlier rows = rows of the (item, user) group preceding this one (only for identified users)
ob = np.lexsort((ts, uid, inv)); ib = inv[ob]; ub = uid[ob]
new_grp = np.r_[True, (ib[1:] != ib[:-1]) | (ub[1:] != ub[:-1])]; grp_start = np.maximum.accumulate(np.where(new_grp, idx, 0)); ident_b = ub != 0; del ib, ub, new_grp
print("sorted", round(time.time() - t0), "s", flush=True)
def before(v):      # sum of v over earlier feeds of other users with the same item, per row (original order)
    ca = np.concatenate([[0.0], np.cumsum(v[oa])]); out = np.empty(tot); out[oa] = ca[blk_start] - ca[item_start]
    cb = np.concatenate([[0.0], np.cumsum(v[ob])]); own = np.where(ident_b, cb[idx] - cb[grp_start], 0.0); o2 = np.empty(tot); o2[ob] = own
    return out - o2
ones = np.ones(tot); n = before(ones); has = n > 0.5; cols = {"aud2_n": np.log1p(np.maximum(n, 0))}
print("rows with an earlier audience:", float(has.mean()), "by split", [float(has[off[i]:off[i + 1]].mean()) for i in range(3)], flush=True)
for k in ("f1", "f2", "f3"):
    x = np.concatenate([np.asarray(kit.flat(s, f"cand_{k}", mmap=True), dtype=np.float64) for s in SP]); ok = (np.abs(x - MISS[k]) > 1e-4).astype(np.float64)
    sw = before(ok); sx = before(x * ok); m = np.where(sw > 0.5, sx / np.maximum(sw, 1), np.nan)
    cols[f"aud2_{k}_mean"] = m; cols[f"aud2_{k}_dev"] = np.where(ok > 0, x - m, np.nan); cols[f"aud2_{k}_miss"] = np.where(has, 1 - sw / np.maximum(n, 1), np.nan)
    print(k, round(time.time() - t0), "s", flush=True)
x5 = np.concatenate([np.asarray(kit.flat(s, "cand_f5", mmap=True), dtype=np.float64) for s in SP]); m5 = np.where(has, before(x5) / np.maximum(n, 1), np.nan)
v5 = np.where(has, before(x5 * x5) / np.maximum(n, 1), np.nan) - m5 * m5; cols["aud2_f5_sd"] = np.sqrt(np.maximum(v5, 0)); cols["aud2_f5_dev"] = x5 - m5; del x5, v5, m5
cols["aud2_anon"] = np.where(has, before((uid == 0).astype(np.float64)) / np.maximum(n, 1), np.nan)
cols["aud2_logH"] = np.where(has, before(rep("H", np.log1p).astype(np.float64)) / np.maximum(n, 1), np.nan)
cols["aud2_logM"] = np.where(has, before(rep("M", np.log).astype(np.float64)) / np.maximum(n, 1), np.nan)
names = list(cols); tr = slice(0, off[1]); stats = {}
import os
if os.environ.get("RAW_ONLY"):      # only the raw columns in the base/feat format (float32 per candidate, NaN = no earlier audience); prep files untouched
    for s in SP: os.makedirs(f"/root/work/s2feat/{s}", exist_ok=True)
    for nm in names:
        x = cols.pop(nm)
        for i, s in enumerate(SP): np.save(f"/root/work/s2feat/{s}/{nm}.npy", x[off[i]:off[i + 1]].astype(np.float32))
    print("RAW_DONE", round(time.time() - t0), "s"); sys.exit(0)
for s in SP:
    np.save(f"/root/work/prep/{s}/extra_aud2.npy", np.zeros((N[s], len(names)), np.float16))
outs = {s: np.load(f"/root/work/prep/{s}/extra_aud2.npy", mmap_mode="r+") for s in SP}
for j, nm in enumerate(names):
    x = cols.pop(nm); mu = np.nanmean(x[tr]); sd = np.nanstd(x[tr]) + 1e-6      # 1-D float64
    line = [nm, f"mean {mu:.4f} std {sd:.4f}"]
    for i, s in enumerate(SP):
        z = (x[off[i]:off[i + 1]] - mu) / sd; line.append(f"{s}: z mean {np.nanmean(z):+.2f} std {np.nanstd(z):.2f} nan {np.isnan(z).mean():.3f}")
        outs[s][:, j] = np.clip(np.nan_to_num(z, nan=0.0), -8, 8).astype(np.float16)
    print(" | ".join(line), flush=True)
for s in SP: outs[s].flush()
json.dump(names, open("/root/work/prep/extra_aud2.json", "w")); print("AUD2_DONE", round(time.time() - t0), "s")
