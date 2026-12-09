# Avito Tech RecSys 2026

Pipeline from the raw competition archive to the submission file: raw data → features → teacher → students → fine-tuning on the
labelled val days → blend → submission. No external data and no precomputed artifacts are used.

**13th place on the private leaderboard.**

Public LB: 32 students + second model family y1 (`run/50_blend.py ... --y1 0.3`) — **0.40314**; 16 students alone — 0.40165.

## Model summary
For every feed the candidates (5–300 items) have to be ranked; the metric is per-feed NDCG with click relevance.

1. **Candidate features** (computed from the event histories of all feeds, no click labels):
   - item popularity among other users before the feed and "after" it — taken from a pool of future feeds thinned to the test
     density (train: a random 1/55 of feeds; the hz32 variant: 1/32 with a U(0, 96 h) horizon, like a test row that sees part of the
     4-day period); co-visits with the user's history; the item's "trajectory" in other users' feeds (shown earlier / later, where);
   - scores of a self-supervised transformer encoder of user trajectories (`enc_*`);
   - **37 "item audience" features**: who saw or interacted with the item before (mean f1–f3, share of anonymous users, history
     length), how similar the current user is to that audience (cosine of user / history-event embeddings), stability of the item's
     position. ≈ +0.0015 on both val and public;
   - probability that the feed was shown without ranking (`explore` model, LightGBM).
2. **Teacher** `t_v2` — mean of 14 nets (3 input sets, d = 128) trained on train clicks only.
3. **Student** (`src/model.py`, recipe `configs/s_h_aud.json`): set-transformer over the feed's candidates (d = 192, feed context) +
   GRU over the user history with selection of the 16 events closest to the candidate + a dense block of 74 inputs. Loss: listwise
   softmax over clicks + teacher distillation (weight 0.5) + an auxiliary position loss; 10 epochs over all of train (3.15 M feeds).
4. **Fine-tuning on the labelled val days**, 5 user folds × 3 seeds: ft24 (4 epochs on 24.09) and fte2 (2 epochs on both days);
   out-of-fold scores on val, fold mean on test.
5. **Blend**: within-feed z-score, mean over the students in each branch; final = 0.5·train-only + 0.25·ft24 + 0.25·fte2.
6. **Second model family (y1)**, `run/60_y1.sh`: 3 own students (d = 384, 4 layers, history up to 256 events, distilled from the same
   teacher) → one epoch on clicks with the audience features and an "exclusive" softmax (2 seeds per student) → fine-tuning on val
   (4 seeds) → z-mean of 24 predictions. Final: 0.7 · z(students) + 0.3 · z(y1).

Val NDCG (out-of-fold): 32 students 0.4061, + y1 0.4071.

## Resources
- GPU: NVIDIA with ≥ 32 GB (we used RTX 5090), CUDA 13.2. Students are trained two per GPU.
- Per host: ≥ 128 CPU cores, ≥ 256 GB RAM (audience features hold 251 M rows in float64; a pair of students ≈ 40 GB),
  ≈ 500 GB disk (19 GB archive, ≈ 60 GB train features, ≈ 40 GB audience features, ≈ 70 GB y1 inputs).
- Time (hosts with 4×RTX 5090, 384–512 cores): features ≈ 1.5 h, teachers 2.3 h, students 4.5 h per 8 nets per host, fine-tuning
  40 min, y1 ≈ 3 h. From scratch: ≈ 11 h on two 4-GPU hosts (16 students), ≈ 16 h on one.
- Environment: Docker image `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime` (Python 3.12, torch 2.15.0); the remaining packages
  with pinned versions are in `requirements.txt` and are installed by `run/00_setup.sh`.

## Running
Data go to `/data/competition`, the working directory is `/root/work`, the code must be at `/root/final_repo`.
`run/env.sh` (sourced by every step) sets:

| variable | default | meaning |
|---|---|---|
| `REPO` | `/root/final_repo` | code location |
| `DATA` | `/data/competition` | unpacked competition data (`train/`, `val/`, `test/`, `sample_submission.parquet`) |
| `W` | `/root/work` | working directory: features, runs, logs |
| `AVITO_DATA`, `AVITO_FLAT`, `AVITO_FEAT`, `AVITO_RUNS`, `AVITO_EXPLORE` | `$DATA`, `$W/flat`, `$W/feat`, `$W/runs`, `$W/explore/p_random.npy` | paths read by `src/*.py` |
| `FEAT_THREADS`, `EXPLORE_THREADS`, `OMP_NUM_THREADS` | 48, 40, 8 | CPU threads for features, LightGBM, torch |

`src/aud/*` and `src/y1/*` use the fixed paths `/root/work` and `/root/kit` (the steps create the `/root/kit` link themselves),
so keep the default `REPO` and `W`. Every step writes `/root/work/logs/<step>.log` and a line to `/root/work/logs/pipeline.log`;
a rerun skips finished steps.

```bash
cp <competition archive> /data/competition.zip
bash run/00_setup.sh                     # packages + unpacking                                       3 min
bash run/10_features.sh                  # flatten, explore, item features -> /root/work/feat        19 min
bash run/11_audience.sh                  # 37 audience columns                                       75 min  (in parallel with 12)
bash run/12_encoder.sh                   # corpora + 4 encoders on 4 GPUs -> enc_*                   27 min
bash run/13_hz32.sh                      # train-feature variant -> /root/work/feat_hz32              1 min
HOST=a bash run/20_teachers.sh           # 8 teachers on 4 GPUs                                       2 h 15 min
HOST=b bash run/20_teachers.sh           # 6 more teachers (another host or a second wave)
bash run/21_dump_teacher.sh              # teacher t_v2 (all 14 runs/*/final.pt on one host)          12 min
HOST=a bash run/30_students.sh           # students ha_s901..908, 2 per GPU                           4 h 30 min
HOST=b bash run/30_students.sh           # ha_s911..918; HOST=c, d — ha_s961..968, ha_s971..978
bash run/40_finetune.sh ha_s901 ... ha_s978                                                          # 40 min per 16 nets
bash run/60_y1.sh                        # second family (4 GPUs)                                     ≈ 3 h
python run/50_blend.py submission.parquet ha_s901 ... ha_s978 --y1 0.3                               # 2 min
```
Teachers need only step 10; steps 11–12 do not depend on them and run in parallel. With several hosts, copy
`/root/work/{feat,feat_hz32,s2feat,teachers}` between them, and for `60_y1.sh` also `/root/work/prep/<split>/extra_{aud2,aud3,hau,hub}.npy`
(written by step 11). For the blend, `runs/<net>/{pred,ft24,fte2}_{val,test}.npy` of all students must be on one host.
`50_blend.py` prints val NDCG per branch and writes the submission: for every (feed_id, item_id) of test, the candidate's rank within
the feed (higher = better).

## Code
| path | what |
|---|---|
| `src/flatten.py` | raw parquet → flat per-candidate / per-history-event arrays |
| `src/explore.py` | "feed shown without ranking" model (LightGBM) |
| `src/feats_pop.py`, `src/feats_traj.py` | item counts before / after the feed, co-visits, trajectories, exposure |
| `src/enc_corpus.py`, `src/encoder.py` | trajectory encoder and its `enc_*` inputs |
| `src/aud/` | 37 audience features (`aud2`, `aud3`, `hau`, `hub`); `kit.py` — flat-data reader and metric |
| `src/data.py`, `src/model.py`, `src/train.py` | input loading, network, training (several nets on one copy of the data) |
| `src/dump_teacher.py` | teacher scores for all train candidates |
| `src/finetune.py` | fine-tuning on val by user folds |
| `src/y1/` | second model family: input preparation, training, val fine-tuning, ensemble |
| `configs/` | teacher recipes (`t_*.json`) and student recipes (`s_h_aud.json`; `s_h.json` — without audience features) |
| `run/` | pipeline steps |

Optional, not in the default blend: `run/31_students_hm.sh` — students with a "candidate ↔ history event" matching block
(`configs/s_h_aud_hm.json`, flags `model.xb`, `ret_heads`, `slots`; one net per GPU — two do not fit in 32 GB); mixed in with
`50_blend.py ... --pool2 0.4 hm_s981,...`. With the flags off the network is identical to the base one.
