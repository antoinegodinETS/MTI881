# Diffusion planning versus classical reinforcement learning

MTI881 term project (ÉTS, fall 2026) — Antoine Godin and Olivier Laroche.
Comparison of Diffuser (diffusion planning) and a PPO baseline on the D4RL Maze2D maze, with sparse
reward (state: position, velocity and goal; action: 2D force; reward 1 at the goal).

Results, analysis and limitations: [`documentation/resultats.md`](documentation/resultats.md).
What is done and what remains: [`documentation/progress.md`](documentation/progress.md).

## Requirements

Windows with **WSL Ubuntu** (`mujoco-py` does not work on Windows) and **Miniconda installed in Ubuntu**.

## Installation

```bash
# 1. Miniconda in Ubuntu (then reopen the terminal)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 2. Project environment
cd /mnt/c/Users/<you>/.../MTI881
bash setup_wsl.sh
conda activate mti881    # in every new terminal
```

`setup_wsl.sh` asks for the `sudo` password, then installs the system packages, MuJoCo 2.1,
the `mti881` conda environment and its environment variables.

After a change to `environment.yml`:

```bash
conda env update -n mti881 -f environment.yml --prune
```

## Usage

From the repository root (`<env>`: `maze2d-umaze-v1`, `maze2d-medium-v1` or `maze2d-large-v1`):

```bash
python script/train.py --env <env> [--steps 1000000]          # trains PPO (~17 min per million steps)
python script/test.py --env <env> [--episodes 10] [--no_render]   # evaluates the model (top-down window through WSLg)
python script/record.py --env <env>                           # records 4 episodes to video/PPO_<env>.gif
```

- The episode length is read from D4RL (300 / 600 / 800 steps): nothing to set by hand.
- `record.py`: options `--episodes`, `--seed`, `--out`, `--model_seed`, `--run`.
- `test.py --seed N`: fixes the start positions (the same as `test_diffuser.py --seed N`) and writes the
  per-episode details to `PPO_logs/<env>/eval_PPO_1_0_seed<N>.csv` (or `--out`). Without `--seed`, nothing is
  seeded or written.
- The other hyperparameters are at the top of `train()` in `script/train.py`.
- Outputs: CSV logs in `PPO_logs/<env>/`, weights in `PPO_preTrained/<env>/PPO_<env>_1_0.pth`
  (always at the repository root, whatever folder the script is run from).
- **Warning**: running `train.py` again on a maze overwrites the model provided for that maze;
  change `run_num_pretrained` in `train.py` to keep it.

## Diffuser

Diffuser is not reimplemented: the code comes from the original repository (`maze2d` branch) and is in
`third_party/diffuser/`. [`UPSTREAM.md`](third_party/diffuser/UPSTREAM.md) gives the commit, the license (MIT)
and the exact list of changes. Training and evaluation go through two scripts of the team:

```bash
python script/train_diffuser.py --env <env> [--steps 50000] [--saves 10]   # trains Diffuser
python script/test_diffuser.py --env <env> [--episodes 10] [--epoch N]     # plans and evaluates in the environment
```

- `test_diffuser.py` plans once per episode, then follows the plan in the real environment with
  Diffuser's controller. It prints the success rate and the D4RL normalized score, measured as in
  `test.py` (at the goal at the last step), and writes the details to `Diffuser_logs/<env>/`.
- The hyperparameters are those of `third_party/diffuser/config/maze2d.py` (umaze: horizon 128,
  64 diffusion steps; medium: 256 and 256; large: 384 and 256). The original training runs 2,000,000
  steps: about 10 days on CPU for umaze (~2.4 steps/s measured), hence the shorter default of `--steps`.
- Weights in `Diffuser_preTrained/<env>/diffusion/H<horizon>_T<diffusion>/state_<N>.pt` (~60 MB each with the
  optimizer state; only the last one of each maze is versioned, ~30 MB without it); `--logbase <folder>` puts them elsewhere, and both scripts must be given the same one.
  The first run downloads the D4RL dataset (35 MB for umaze) to `~/.d4rl/datasets`,
  or to `D4RL_DATASET_DIR` if that variable is set.
- `state_<N>.pt` is rewritten every 1000 steps until the next label: the actual step is printed at
  evaluation. During training, only evaluate labels that already have a next one.
- **Warning**: running `train_diffuser.py` again with the same `--logbase` overwrites the existing weights,
  unless `--resume` is given (see below).

### Training on GPU

Tested on an RTX 2060 (6 GB): ~21 steps/s on umaze, ~17 on medium, ~13 on large, under 1.2 GB of video memory.

```bash
# 1. In Ubuntu (WSL). On Windows, install a recent NVIDIA driver for the RTX 2060;
#    do not install a driver or CUDA in Ubuntu. This command must list the card:
nvidia-smi

# 2. Installation, with Miniconda already installed in Ubuntu (see Installation)
git clone https://github.com/antoinegodinETS/MTI881.git
cd MTI881
bash setup_wsl.sh environment-gpu.yml
conda activate mti881-gpu    # in every new terminal

# 3. Check: must print True, then the name of the card
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Throughput measurement (~1 min on GPU)
python -u script/train_diffuser.py --steps 1000 --saves 1 --logbase /tmp/diffuser_debit | grep -E '^device|^gpu memory|^[0-9]+: '

# 5. Full training, one checkpoint every 20,000 steps (~6 GB in total)
mkdir -p Diffuser_logs/maze2d-umaze-v1
nohup python -u script/train_diffuser.py --steps 2000000 --saves 100 \
    > Diffuser_logs/maze2d-umaze-v1/train_gpu.log 2>&1 &
tail -f Diffuser_logs/maze2d-umaze-v1/train_gpu.log | grep -E '^[0-9]+: '   # Ctrl+C only stops the display

# 6. Evaluating a checkpoint without waiting for the end (here the first one, on CPU to leave the GPU to training)
CUDA_VISIBLE_DEVICES= python script/test_diffuser.py --epoch 20000 --episodes 100
```

- **Throughput**: the measurement must print `device : cuda`. Each line ends with `t:`, the duration of 100 steps
  in seconds (ignore the first one): the throughput is `100 / t` steps/s and the total duration `2,000,000 / throughput`.
  CPU reference: `t: 42`. If the line says `device : cpu`, do not run step 5.
- **Video memory**: an RTX 2060 has 6 GB or 12 GB depending on the model. The measurement ends with
  `gpu memory : peak X GB of Y GB`, the peak reserved by PyTorch and the memory of the card. Check that X stays
  well under Y before running step 5 (about 1 to 1.2 GB depending on the maze).
- **Weights**: `Diffuser_preTrained/maze2d-umaze-v1/diffusion/H128_T64/state_<N>.pt`, with `N` = 0, 20000,
  40000, etc. `--epoch 20000` is only complete once `state_40000.pt` exists. To evaluate on another
  machine, copy the whole `H128_T64/` folder (the `.pkl` files and the `.pt`), then pass `--logbase`: a model
  trained on GPU also loads on CPU.
- **Resuming**: after an interruption, run the same command with `--resume` (same `--env`, `--steps`,
  `--saves` and `--logbase`): training continues from the latest checkpoint, with its optimizer state, up to
  the same total (at most 1000 steps are redone). Checkpoints written before this option have no optimizer
  state: they can be evaluated but not resumed. Prevent Windows from going to sleep during training: sleep
  interrupts WSL.

Training on the Alliance clusters (Rorqual, H100 slices, chained 24 h jobs): [`cluster/README.md`](cluster/README.md).

### Medium and large: dataset memory

The original code allocates `max_n_episodes × max_path_length` rows per field for the dataset, too much for
8 GB of RAM. These options reduce it without losing data (they stay above the longest segment and the
number of episodes of each dataset, see [results](documentation/resultats.md#training-details)):

```bash
python -u script/train_diffuser.py --env maze2d-medium-v1 --steps 500000 --saves 25 --max_path_length 13056 \
    > Diffuser_logs/maze2d-medium-v1/train_gpu.log 2>&1
python -u script/train_diffuser.py --env maze2d-large-v1 --steps 500000 --saves 25 --max_path_length 30496 \
    --max_n_episodes 1100 > Diffuser_logs/maze2d-large-v1/train_gpu.log 2>&1

python script/test_diffuser.py --env maze2d-medium-v1 --episodes 100   # last checkpoint; --epoch N for another
python script/test_diffuser.py --env maze2d-large-v1 --episodes 100
```

### Plan figures

```bash
python script/plot_diffuser_plans.py [--seed 1] [--out figures]   # umaze, ~20 s on CPU, with the last checkpoint
python script/plot_diffuser_plans.py --env maze2d-medium-v1      # ~1 min 15 s on CPU, versioned weights
python script/plot_diffuser_plans.py --env maze2d-large-v1       # ~2 min on CPU, versioned weights
```

The versioned medium and large figures use the 2 M-step Rorqual checkpoints, which are not versioned: with each
run's configs and `state_1980000.pt` copied to `cluster_runs/<maze>_steps2000000_seed1/maze2d-<maze>-v1/diffusion/H*_T*/`
(gitignored), on CPU:

```bash
CUDA_VISIBLE_DEVICES= python script/plot_diffuser_plans.py --env maze2d-medium-v1 \
    --logbase cluster_runs/medium_steps2000000_seed1 --epoch 1980000 --seed 1
CUDA_VISIBLE_DEVICES= python script/plot_diffuser_plans.py --env maze2d-large-v1 \
    --logbase cluster_runs/large_steps2000000_seed1 --epoch 1980000 --seed 1
```

Writes PNGs on the maze map, with the actual step and the seed in the title and the file name (and the maze
name for medium and large); three per maze are versioned in `figures/`, all at actual step 1,999,000:

- `plan_vs_executed_*`: plan and path actually executed from four cells, including the farthest from the goal;
- `plan_samples_start*`: 12 plans sampled with the same start and the same goal, without selection; the title
  measures how much they differ (medium and large: a start from which two routes of the same length lead to the goal);
- `denoising_start*`: one plan, from noise (t = 64 on umaze, 256 on medium and large) to the final plan (t = 0).

### Route counts (multimodality)

`count_routes.py` finds, from the maze layout, the starts with at least two routes to the D4RL goal of equal or
near-equal length, samples N Diffuser plans and N stochastic PPO episodes from each, and counts the route each
one takes (definitions in the script's docstring and in the
[results](documentation/resultats.md#plan-figures-and-multimodality)). umaze has a single route: nothing to count.
With the 2 M-step checkpoints copied to `cluster_runs/` as above, on CPU:

```bash
python script/count_routes.py --env maze2d-large-v1 --starts_only --tolerance 6   # the starts and their routes, no model
CUDA_VISIBLE_DEVICES= python -u script/count_routes.py --env maze2d-medium-v1 \
    --logbase cluster_runs/medium_steps2000000_seed1 --epoch 1980000 --samples 40 --tolerance 6 --seed 1
CUDA_VISIBLE_DEVICES= python -u script/count_routes.py --env maze2d-large-v1 \
    --logbase cluster_runs/large_steps2000000_seed1 --epoch 1980000 --samples 40 --tolerance 6 --seed 1
```

- `--tolerance 6` keeps the routes at most 6 cell steps longer than the shortest one; the summary is printed for
  tolerances 0, 2, 4 and 6 from the same run. Other options: `--min_share 0.1`, `--ppo_std 0.45` (std of the
  stochastic PPO policy), `--no_diffuser`, `--no_ppo`, `--out` (another root for the outputs).
- Time on this PC's CPU (8 threads), 40 samples per start: ~9 min for medium (11 starts), ~33 min for large (23 starts), almost
  all of it Diffuser sampling (~1.1 s per plan on medium, ~1.8 s on large); PPO takes under 6 min.
- Outputs: `Diffuser_logs/<env>/routes_step<step>_seed<seed>.csv` and
  `PPO_logs/<env>/routes_PPO_1_0_std<std>_seed<seed>.csv` (one row per start: route lengths and cuts, count per
  route, through a wall, other, and for PPO no goal and the greedy route), `figures/<env>_routes_step<step>_seed<seed>.png`.
  The committed run log is `Diffuser_logs/routes_eval.log`.

## Multi-seed evaluation

`eval_multiseed.py` evaluates the provided Diffuser and PPO weights on several seeds (start positions),
without retraining, then aggregates the results. On the GPU PC:

```bash
conda activate mti881-gpu
cd ~/MTI881 && git pull
python script/eval_multiseed.py 2>&1 | tee Diffuser_logs/multiseed_eval.log
# Diffuser and PPO, umaze, medium and large, seeds 1 to 5, 100 episodes each
```

- Options: `--methods diffuser ppo`, `--mazes umaze medium large`, `--seeds 1 2 3 4 5`, `--episodes 100`,
  `--diffuser-epoch umaze=1980000 medium=480000 large=480000` (label `N` of `state_N.pt`, by default the versioned
  weights), `--diffuser-logbase medium=cluster_runs/medium_steps2000000_seed1` (checkpoint folder per maze, by default
  `Diffuser_preTrained`), `--out-root` (output folder, by default the repository), `--summary`.
- The 2 M-step medium and large Diffuser checkpoints (trained on Rorqual) are not versioned. The 2 M-step results
  (`Diffuser_logs/multiseed_summary_2M.csv`) were produced by copying each run's `state_1980000.pt` into
  `Diffuser_preTrained/<env>/diffusion/H*_T*/` (see the [cluster README](cluster/README.md#8-back-to-the-pc)), then
  `python script/eval_multiseed.py --diffuser-epoch medium=1980000 large=1980000 --summary Diffuser_logs/multiseed_summary_2M.csv`.
- Uses CUDA if available, otherwise the CPU. An evaluation already done (its CSV exists) is skipped: running the
  same command again resumes after an interruption. A CSV with another number of episodes stops the script.
- Outputs:
  - `Diffuser_logs/<env>/eval_step<actual step>_seed<N>.csv` (the existing `_seed1` files are reused);
  - `PPO_logs/<env>/eval_PPO_1_0_seed<N>.csv`;
  - `Diffuser_logs/multiseed_summary.csv`: per method and maze, success, reached and normalized score as mean ±
    std across seeds, and the mean of the per-seed standard errors (`score_se_mean`); the same table is printed.

## Generalization to new goals

Research question 2: does Diffuser reach goals it was not evaluated on better than PPO? The variable-goal
Maze2D (`script/random_goal_env.py`) keeps the mazes, dynamics, sparse reward, episode length and success
(at the goal at the last step) of D4RL; only the goal moves. Each episode draws one goal from a fixed split of the
open cells, set through D4RL's `set_target`, so the reward and the goal in the observation follow it. The start is
drawn as in D4RL, on any other open cell.

- **Split** (`script/goal_split.json`, versioned, seed 0): about 25 % of the open cells are held-out goals
  (`test`), the others are training goals (`train`). The D4RL goal cell is always a training goal, so a held-out
  goal is new to every model. umaze: 5 train / 2 held-out, medium: 19 / 7, large: 34 / 12.
  `python script/random_goal_env.py` prints the split as maps; `--check` verifies the json against a fresh generation.
- **Checks** (a few seconds): `python script/check_random_goal_env.py` (split, goal sets, start ≠ goal,
  seeding, reward that follows the goal).

On the GPU PC:

```bash
conda activate mti881-gpu
cd ~/MTI881 && git pull
python script/check_random_goal_env.py

# 1. Goal-conditioned PPO, one run per maze (~17 min per million steps): a new train goal every episode
for maze in umaze medium large; do
    python -u script/train.py --env maze2d-$maze-v1 --random_goals 2>&1 | tee PPO_logs/train_goals_$maze.log
done

# 2. Evaluation: Diffuser, fixed-goal PPO and goal-conditioned PPO, train vs held-out goals, seeds 1 to 5, 100 episodes each
python script/eval_generalization.py 2>&1 | tee Diffuser_logs/generalization_eval.log
```

- `train.py --random_goals` trains **5,000,000 steps by default** (1,000,000 without it): a longer default, not
  tuned, because the policy must learn up to 34 goals instead of one; `--steps` overrides it. The other
  hyperparameters are those of the fixed-goal run.
- Training outputs, which never touch the provided fixed-goal model: weights
  `PPO_preTrained/<env>/PPO_<env>_goals_1_0.pth`, logs `PPO_logs/<env>/random_goals/PPO_<env>_goals_log_<n>.csv`
  (same columns, success per interval). Running it again overwrites these weights.
- Diffuser is not retrained: `test_diffuser.py --goals train|test` conditions each plan on the episode's goal (last
  state of the plan). `test.py --goals train|test [--goal_weights]` does the same for PPO, with the fixed-goal or
  the goal-conditioned weights. The reported results use the 2 M-step Diffuser checkpoints on all three mazes: copy
  them in as for `eval_multiseed.py` above and pass `--diffuser-epoch medium=1980000 large=1980000`.
- `eval_generalization.py` methods: `diffuser`, `ppo` (fixed-goal weights: the baseline never trained for other
  goals) and `ppo_goals` (goal-conditioned weights, skipped with a message until they exist). Options as in
  `eval_multiseed.py`, plus `--goal-sets train test`. A given seed gives the same goals and starts to every method.
  An evaluation already done is skipped, so the same command resumes, or adds `ppo_goals` once it is trained.
- Outputs:
  - `Diffuser_logs/<env>/generalization/eval_step<actual step>_<train|test>_seed<N>.csv`;
  - `PPO_logs/<env>/generalization/eval_PPO_1_0_<train|test>_seed<N>.csv` (fixed-goal PPO) and
    `eval_PPO_goals_1_0_<train|test>_seed<N>.csv` (goal-conditioned PPO);
  - per episode: goal set, goal cell, start cell, start position, reward, score, success, reached;
  - `Diffuser_logs/generalization_summary.csv`: per method, maze and goal set, success, reached and normalized
    score as mean ± std across seeds, and the number of distinct goal cells drawn; the same table is printed.
- The D4RL normalized score uses reference returns measured for the D4RL goal: with other goals it only compares
  methods on the same goals and starts, not with the fixed-goal results. Success is the main metric here.

## Trajectory length

Steps from the start to the goal, for Diffuser and PPO on the same seeds and starts. `test_diffuser.py` and
`test.py` add two columns at the end of their per-episode CSVs (the other columns and the episodes themselves are
unchanged):

- `steps_to_goal`: first step at the goal, by the criterion of `reached` (reward 1, within 0.5 of the goal);
- `path_to_goal`: distance travelled up to that step, the sum of the position displacements from the start.

Both are empty when the goal is never reached. They replace the proxy "episode length minus `reward`", which is
wrong for an episode that leaves the goal after reaching it (a start next to the goal, for example). The committed
CSVs predate these columns: the fixed-goal evaluation is run again into its own folder. On the GPU PC, with
`cluster_runs/` copied as in [Sample efficiency](#sample-efficiency) (only `state_1980000.pt` is needed here):

```bash
conda activate mti881-gpu
cd ~/MTI881 && git pull
mkdir -p trajectory_eval
python script/eval_multiseed.py --diffuser-epoch medium=1980000 large=1980000 \
    --diffuser-logbase medium=cluster_runs/medium_steps2000000_seed1 large=cluster_runs/large_steps2000000_seed1 \
    --out-root trajectory_eval 2>&1 | tee trajectory_eval/multiseed_eval.log
# Diffuser 2M and fixed-goal PPO, umaze, medium and large, seeds 1 to 5, 100 episodes each
```

- Same models, seeds and episodes as `Diffuser_logs/multiseed_summary_2M.csv`; the committed results are not
  touched. Rough time on the RTX 2060: about 45 min (planning ~0.5 s per episode on umaze and ~1.9 s on medium
  and large, 500 episodes per maze and method; PPO takes a few minutes).
- Outputs in `trajectory_eval/`: the per-episode CSVs under `Diffuser_logs/<env>/` and `PPO_logs/<env>/`, and
  `Diffuser_logs/multiseed_summary.csv` with, in addition to the usual columns, `successes` (successful episodes,
  all seeds) and `steps_to_goal_*` / `path_to_goal_*`: mean ± std across seeds of the per-seed means, **successful
  episodes only**. The printed table shows them as `steps | distance`.
- The script ends by comparing each new CSV with the committed CSV of the same name, episode by episode (start,
  success, reward). Starts always match, and PPO matched exactly in a CPU check (umaze, seeds 1 and 2). Diffuser is
  deterministic for a given seed on a given device, but CUDA and the CPU draw different noise: against a committed
  CSV made on the other device, the starts and successes match but some rewards differ by a step or two (on CPU,
  umaze seed 1 matches exactly and seed 2, evaluated on the GPU, does not).
- The same for the moving goals (optional), about 1 h 30 on the RTX 2060 (twice as many Diffuser episodes, both
  goal sets): `python script/eval_generalization.py` with the same `--diffuser-epoch`, `--diffuser-logbase` and
  `--out-root trajectory_eval`; its summary (`trajectory_eval/Diffuser_logs/generalization_summary.csv`) gets the
  same columns.

## Sample efficiency

Success rate against training steps. `eval_sample_efficiency.py` evaluates every Diffuser checkpoint `state_N.pt`
of a run folder (fixed D4RL goal, like `test_diffuser.py`) and reads PPO's success from its committed training
logs (no new PPO evaluation), then draws one figure per maze.

- **Diffuser steps** are gradient steps on the offline D4RL dataset (no interaction with the environment);
  **PPO steps** are environment interactions. The figure puts them on two panels with their own x axes: they are
  not comparable.
- PPO's curve is the success of its training episodes (exploration noise included), averaged over bins of
  `--ppo-bin` environment steps (50,000), for the fixed-goal run (`PPO_logs/<env>/PPO_<env>_log_<n>.csv`, highest
  `n`: the run of the provided weights) and the goal-conditioned run (`PPO_logs/<env>/random_goals/`, a new train
  goal every episode). A diamond marks the greedy evaluation of the final weights from the committed CSVs.

On the GPU PC, first copy the medium and large runs with all their checkpoints (~1.2 GB per maze, 20 checkpoints:
every 100,000 labels plus `state_1980000.pt`) to `~/MTI881/cluster_runs/`, from the copy of the other PC or from
Rorqual ([cluster README](cluster/README.md#8-back-to-the-pc), without `--exclude`):

```bash
# from a copy of the folder, e.g. on the Windows side (path to adapt)
rsync -avh /mnt/c/Users/<you>/.../MTI881/cluster_runs/ ~/MTI881/cluster_runs/
ls ~/MTI881/cluster_runs/*/maze2d-*-v1/diffusion/H*_T*/   # configs (.pkl, args.json) and state_*.pt

conda activate mti881-gpu
cd ~/MTI881 && git pull
python script/eval_sample_efficiency.py --every 100000 2>&1 | tee Diffuser_logs/sample_efficiency_eval.log
# umaze, medium and large, seed 1, 100 episodes per checkpoint
```

- Run folders (`--logbase MAZE=FOLDER`, laid out as `FOLDER/<env>/diffusion/H*_T*/state_N.pt`, only read):
  by default `umaze=Diffuser_preTrained` (the GPU run of umaze, whatever checkpoints are left there),
  `medium=cluster_runs/medium_steps2000000_seed1`, `large=cluster_runs/large_steps2000000_seed1`. A maze without
  its folder is skipped for Diffuser (its PPO panel is still drawn).
- `--every 100000` keeps the labels that are multiples of 100,000 plus the last one: the spacing of the medium and
  large runs, and 20 instead of up to 100 checkpoints for umaze (one every 20,000 steps). Without it, every
  checkpoint found is evaluated. The actual step of each checkpoint is read from it (a label can lag behind its
  step, e.g. `state_1000000.pt` at step 1,019,000 after a resumed chunk).
- Other options: `--mazes`, `--seeds 1` (several seeds: mean ± std across seeds, a band on the figure),
  `--episodes 100`, `--ppo-bin 50000`, `--skip-diffuser` (PPO curves only, a few seconds), `--out-root`.
- Rough time on the RTX 2060 with `--every 100000`, seed 1: ~20 min for umaze, ~1 h each for medium and large
  (20 checkpoints × 100 plans of ~1.9 s). An evaluation already done is skipped: the same command resumes.
- Outputs (under `--out-root`, by default the repository):
  - `Diffuser_logs/<env>/sample_efficiency/state<N>_seed<S>.csv`: per-episode CSV of each checkpoint;
  - `Diffuser_logs/<env>/sample_efficiency.csv`: one row per checkpoint (label, actual step, seeds, episodes,
    success, reached and normalized score, mean and std across seeds);
  - `PPO_logs/<env>/sample_efficiency.csv`: the binned PPO curves;
  - `figures/<env>_sample_efficiency.png`.

## Training graphs (TensorBoard)

The training runs do not write TensorBoard data: `logs_to_tensorboard.py` converts the versioned logs
afterwards, with one run per training.

```bash
conda env update -n mti881 -f environment.yml --prune   # environment already installed: adds tensorboard
python script/logs_to_tensorboard.py [--out tensorboard_logs]
tensorboard --logdir tensorboard_logs --samples_per_plugin scalars=25000   # http://localhost:6006
```

- Without `--samples_per_plugin`, TensorBoard only shows a sample of 1000 points per curve.
- Read the **STEP** axis, the actual training step, and set smoothing to 0 to see the raw values.
- One run per Diffuser GPU training (`diffuser_<maze>_gpu_seed1`) and per PPO log, goal-conditioned PPO logs
  included (`ppo_goals_<maze>_log_<n>`, from `PPO_logs/<env>/random_goals/`); the
  evaluations are found from the files `Diffuser_logs/<env>/eval_step<step>_seed<seed>.csv`.
- Meaning of each curve: [results](documentation/resultats.md#tensorboard-graphs-meaning-of-the-tags).

## Structure

```
script/          # ppo.py (PPO agent), train.py, test.py, record.py; train_diffuser.py, test_diffuser.py;
                 # eval_multiseed.py (several seeds), plot_diffuser_plans.py (plan figures), count_routes.py (routes),
                 # logs_to_tensorboard.py (graphs); random_goal_env.py + goal_split.json (variable goal),
                 # check_random_goal_env.py, eval_generalization.py (train vs held-out goals);
                 # trajectory.py (steps and distance to the goal), eval_sample_efficiency.py
third_party/     # reused code: diffuser/ (see UPSTREAM.md)
cluster/         # Diffuser training on the Alliance clusters (see cluster/README.md)
video/           # PPO_<env>.gif: the trained agent in action, one GIF per maze
figures/         # Diffuser plans on the maze (PNG)
documentation/   # results and analysis (resultats.md), progress (progress.md), project statement and proposal (PDF)
PPO_logs/  PPO_preTrained/   # provided logs and trained models
Diffuser_logs/   # Diffuser logs and evaluations, multi-seed summary, generalization_smoke_20ep/ (moving-goal smoke test);
                 # Diffuser_preTrained/ (weights, only the last one of each maze is versioned)
setup_wsl.sh     # installation in WSL
environment.yml  # mti881 conda environment; environment-gpu.yml: CUDA variant mti881-gpu
```

## Troubleshooting

- `conda` not found: reopen the Ubuntu terminal after installing Miniconda.
- "GLEW initalization error": `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so` is needed
  (already set by `setup_wsl.sh`; run `conda activate mti881` again).
- No window: `echo $DISPLAY` must print `:0`; otherwise use `test.py --no_render` and `record.py`.
- Out of memory when training medium or large: see
  [Medium and large: dataset memory](#medium-and-large-dataset-memory).
- TensorBoard still shows `diffuser_umaze_cpu_seed1`: folder from an old version of the converter,
  delete it from `tensorboard_logs/`.

## Credits and references

The PPO code is adapted from [nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch).
The Diffuser code is taken as is in `third_party/diffuser/` (MIT license), with small
changes listed in [`UPSTREAM.md`](third_party/diffuser/UPSTREAM.md).

- Diffuser (paper): <https://arxiv.org/abs/2205.09991>
- Diffuser (repository): <https://github.com/jannerm/diffuser>
- D4RL tasks: <https://github.com/Farama-Foundation/d4rl/wiki/Tasks>
- PPO-PyTorch: <https://github.com/nikhilbarhate99/PPO-PyTorch>
