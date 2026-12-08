"""z-mean inside the feed over several val-fine-tuning seeds of several members.
python ensft.py OUT ftnd_,ftnd2_,ftnd3_,ftnd4_ member1 member2 ...   -> /root/work/OUT/{val,test}.npy, submission.parquet; prints val NDCG per seed and total"""
import sys, os, numpy as np
sys.path.insert(0, "/root/kit"); import kit
OUT = sys.argv[1]; PREF = sys.argv[2].split(","); MM = sys.argv[3:]; R = "/root/work/runs"
def zm(split, pref):
    f = kit.read_feeds(split); M = f["M"].astype(np.int64); fid = np.repeat(np.arange(len(M)), M); acc = 0; n = 0
    for p in pref:
        for r in MM:
            s = np.load(f"{R}/{p}{r}/{split}.npy").astype(np.float64); s -= (np.bincount(fid, weights=s) / M)[fid]
            acc = acc + s / (np.sqrt(np.bincount(fid, weights=s * s) / M) + 1e-6)[fid]; n += 1
    return (acc / n).astype(np.float32), M
y = kit.flat("val", "cand_target").astype(np.float64); fold = np.load("/root/kit/val_fold.npy").astype(int)
for name, pref in [(p, [p]) for p in PREF] + [("all", PREF)]:
    v, M = zm("val", pref); n0 = kit.ndcg_per_feed(v, y, M); print(name, round(float(n0.mean()), 5), [round(float(n0[fold == k].mean()), 4) for k in range(5)], flush=True)
os.makedirs(f"/root/work/{OUT}", exist_ok=True); np.save(f"/root/work/{OUT}/val.npy", v); t, _ = zm("test", PREF); np.save(f"/root/work/{OUT}/test.npy", t)
kit.write_submission(t, f"/root/work/{OUT}/submission.parquet")
