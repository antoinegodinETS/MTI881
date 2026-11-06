# Diffuser training on the Alliance clusters (Rorqual)

Scripts to train Diffuser on the Digital Research Alliance of Canada GPU clusters: Rorqual first
(H100 MIG slices, Slurm, no internet on compute nodes). Steps in order; commands run on the Rorqual
login node unless marked **PC**.

One team member runs the cluster work: only the Rorqual user `godinets` uses it, so the paths, the GitHub SSH
key, the virtualenv and the runs below are that account's. Someone else would set up their own copy with their
user name (`MTI881_USER` in `env.sh`).

| File | Role |
|---|---|
| `env.sh` | environment of every job and of the login shell: account, paths, modules, virtualenv, MuJoCo |
| `setup.sh` | one-time setup on the login node (Python 3.10 virtualenv, MuJoCo 2.1.0, wheels, import check) |
| `bench_diffuser.sh` | 15-min job: training speed per maze on one GPU size |
| `train_diffuser.sh` | training job: one maze and seed, as a chain of resumable chunks of at most 24 h |

## 1. First login

```bash
ssh godinets@rorqual.alliancecan.ca        # PC (WSL); your user name; password or key, then Duo
ls -l ~ ~/links; diskusage_report          # project and scratch paths (env.sh assumes ~/links/projects and ~/links/scratch)
```

Already checked on Rorqual (first login, 2026-11-04):

- Account `def-chdesa` (the course professor's default allocation), set in `env.sh`. `rrg-josedolz` also
  appears for one of us: it is another group's allocation; use it only with that group's agreement.
- `module load StdEnv/2023 python/3.10` gives `python/3.10.13`.
- OSMesa is in the CVMFS Gentoo layer (`.../gentoo/2023/x86-64-v3/usr/include/GL/osmesa.h`,
  `usr/lib64/libOSMesa.so`): the virtualenv setup (Plan A) applies. Were it missing, setup would stop at
  its step 3; the fallback is Plan B of the cluster report (section 4.5, Apptainer image).
- GPU names Slurm accepts (`sinfo -o "%G"`): `h100` (whole GPU), `nvidia_h100_80gb_hbm3_1g.10gb`,
  `nvidia_h100_80gb_hbm3_2g.20gb`, `nvidia_h100_80gb_hbm3_3g.40gb`. The short `h100_1g.10gb` form is rejected.
- Setup (step 2) completed and GPU check (step 3) passed on 2026-11-04: `nvidia_h100_80gb_hbm3_1g.10gb` slice,
  about 31 steps/s on umaze.
- Benchmark (step 4), 2026-11-04, steps/s for umaze / medium / large: 1g.10gb 34.9 / 32.6 / 29.2 (2M steps in
  15.9 / 17.0 / 19.0 h), 2g.20gb 39.2 / 38.7 / 36.6, 3g.40gb 38.0 / 38.3 / 37.8; peak GPU memory 0.26 / 0.35 /
  0.44 GB. The full-H100 job was cancelled (3g was no faster than 2g). Chosen: the 1g.10gb slice, the cheapest,
  on which each 2M run fits in one 24 h chunk (N = 1).

## 2. Setup (once, about 30 min)

```bash
# code: the repository in ~/MTI881, over SSH (the cluster account's SSH key is registered on GitHub)
git clone git@github.com:antoinegodinETS/MTI881.git ~/MTI881
cd ~/MTI881
nano cluster/env.sh                                     # check MTI881_ACCOUNT=def-chdesa
bash cluster/setup.sh
```

`setup.sh` stops at the first problem with what to do, and can be run again: finished steps are skipped.
The first time, it stops at step 4 and prints the command that copies the three D4RL datasets (243 MB)
from the PC (WSL) into the project space; run it on the PC, then `bash cluster/setup.sh` again.
It ends with `OK python 3.10... torch 2.6...` and `OK diffuser imports`, then marks the virtualenv as ready
(`~/venvs/mti881/.mti881-setup-ok`): `env.sh` activates it only then, so a virtualenv left unfinished by a
failed run is never used by a job; the next `setup.sh` completes it (or rebuilds it if it has no working pip).
A virtualenv built before this marker existed (or by hand) needs one more `bash cluster/setup.sh`.
Every later session starts with `cd ~/MTI881 && source cluster/env.sh`: it loads the modules and the
virtualenv, and makes `sbatch` charge `MTI881_ACCOUNT`.

## 3. GPU check (interactive, a few minutes)

```bash
salloc --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=2 --mem=15G --time=1:00:00
source cluster/env.sh && mti881_stage_datasets
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -u script/train_diffuser.py --steps 1000 --saves 1 --logbase $SLURM_TMPDIR/t | grep -E '^device|^gpu memory|^[0-9]+: '
exit
```

## 4. Benchmark

```bash
for g in nvidia_h100_80gb_hbm3_{1g.10gb,2g.20gb,3g.40gb} h100; do sbatch --gpus=$g:1 cluster/bench_diffuser.sh; done
cat bench-diffuser-*.out       # after ~15 min, one file per GPU size
```

Each file shows `nvidia-smi -L` (the size), then per maze: `medium: 16.7 steps/s -> 2000000 steps in 33.3 h ->
--array=1-2%1 --time=24:00:00`. Use the smallest size whose rate is at least ~80% of the full H100's
(probably `nvidia_h100_80gb_hbm3_1g.10gb`); if it is not 1g, change the `--gpus` line of `train_diffuser.sh`.

## 5. Chunks: N and `--time`

A run is a job array of N chunks that run one after the other (`%1`). Each chunk resumes the run from its
latest checkpoint, stops 10 min before its time limit to copy the run to the project space, and the chunk that
completes the run cancels the remaining ones. So:

- `--time=24:00:00` (24 h is the largest partition with most GPU nodes; at least 1 h).
- `N = ceil(steps / rate / 3600 × 1.1 / 23.5)` (rate in steps/s; 10% margin; 23.5 usable hours per chunk),
  as printed by the benchmark. A spare chunk costs nothing: it is cancelled if not needed.
- Each restart redoes at most 1000 steps (the checkpoint interval, about 1 min).

With the RTX 2060 rates (medium ~17 steps/s, large ~13), 2,000,000 steps take ~33 h and ~43 h: N = 2 for both.

## 6. Submit: 2,000,000 steps on medium and large

```bash
cd ~/MTI881 && source cluster/env.sh
sbatch --array=1-2%1 --time=24:00:00 cluster/train_diffuser.sh medium 1 2000000   # N = 1 from the benchmark, +1 spare
sbatch --array=1-2%1 --time=24:00:00 cluster/train_diffuser.sh large 1 2000000
```

- Arguments: maze (`umaze`, `medium`, `large`), seed (default 1), total steps (default 2,000,000).
  The maze arguments and the hyperparameters are the repository defaults; one checkpoint label every
  steps/100 (`--saves 100`, as the umaze 2M run).
- The run folder is `$MTI881_SCRATCH/diffuser/<maze>_steps<steps>_seed<seed>/` (same for every chunk):
  `train.log` (training output of all chunks), `chunks.txt` (job and commit of each chunk), and the
  checkpoints in `maze2d-<maze>-v1/diffusion/H*_T*/`. After each chunk it is copied to
  `$MTI881_PROJECT/results/diffuser/` (scratch is purged after 60 days).
- Not complete after the N chunks: submit the same command again; it continues from the latest checkpoint.
  The same command on a complete run exits at once.
- Checkpoints now hold the optimizer state: about 60 MB each, so ~6 GB per 2M run with 100 labels.

## 7. Monitoring

```bash
sq                                                          # PD = pending (with reason), R = running
tail -f $MTI881_SCRATCH/diffuser/medium_steps2000000_seed1/train.log | grep -E '^[0-9]+: '   # step: loss ... | t: s per 100 steps
cat diffuser-<arrayid>_<chunk>.out                          # chunk: node, start/stop, status, copy
sacct -j <arrayid> --format=JobID,State,Elapsed,MaxRSS      # all chunks
seff <arrayid>_<chunk>                                      # use vs. request, after a chunk
```

The Metrix portal (`https://metrix.rorqual.alliancecan.ca`) shows the GPU use of each job.

## 8. Back to the PC

```bash
# PC (WSL), from the repository: one run, without the intermediate checkpoints, then the chosen one
R=godinets@rorqual.alliancecan.ca:links/projects/def-chdesa/godinets/mti881/results/diffuser   # your user name
rsync -avh --exclude 'state_*.pt' $R/medium_steps2000000_seed1 cluster_runs/
rsync -avh $R/medium_steps2000000_seed1/maze2d-medium-v1/diffusion/H256_T256/state_1980000.pt \
    cluster_runs/medium_steps2000000_seed1/maze2d-medium-v1/diffusion/H256_T256/
python script/test_diffuser.py --env maze2d-medium-v1 --logbase cluster_runs/medium_steps2000000_seed1 --episodes 100
```

Without `--exclude` every label is copied (~6 GB). `state_1980000.pt` is the last label of a 2M run (written at
step 1,999,000); `test_diffuser.py` prints the actual step. `eval_multiseed.py` and `eval_generalization.py` read it
with `--diffuser-logbase medium=cluster_runs/medium_steps2000000_seed1 --diffuser-epoch medium=1980000` (or copy the
run's `H*_T*/` content into `Diffuser_preTrained/<env>/diffusion/` and pass only `--diffuser-epoch`).
