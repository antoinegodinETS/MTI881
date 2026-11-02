# Results and analysis

Results of the MTI881 project: PPO baseline and Diffuser on D4RL Maze2D (`maze2d-umaze-v1`, `maze2d-medium-v1`,
`maze2d-large-v1`). Installation and commands are in the [README](../README.md).

Conventions used throughout:

- **Success**: the agent is at the goal at the **last step** of the episode (not just passed through the goal).
  "Reached" (`reached`): it touched the goal at least once.
- **D4RL normalized score**: 0 = random policy, 100 = D4RL's "expert" controller (not optimal, hence
  scores above 100). The reward is 1 per step spent at the goal: the score therefore mostly measures
  **how long** the agent stays at the goal, see [Why lead with the success rate](#why-lead-with-the-success-rate).
- **± standard error**: standard deviation of per-episode scores divided by √(number of episodes).
- **Actual step**: training step at which the checkpoint was written, displayed by `test_diffuser.py`. It differs from
  the label of the `state_<N>.pt` file (see [Known limits](#known-limits)).
- All Diffuser evaluations cover 100 episodes with `--seed 1`: same start positions from one
  model to another for a given maze.

## PPO

Provided models (`PPO_preTrained/<env>/PPO_<env>_1_0.pth`), 1 M steps each, seed 1, default parameters of
`train.py`. Evaluation over 100 episodes, without exploration noise:

| Maze | Success | D4RL normalized score | Video |
|---|---|---|---|
| `maze2d-umaze-v1` | **100%** | **162.4** | [GIF](../video/PPO_maze2d-umaze-v1.gif) |
| `maze2d-medium-v1` | **100%** | **180.9** | [GIF](../video/PPO_maze2d-medium-v1.gif) |
| `maze2d-large-v1` | **51%** | **122.6** | [GIF](../video/PPO_maze2d-large-v1.gif) |

- **umaze, medium**: the agent reaches the goal and stays there from every start cell.
- **large**: succeeds from cells 4 cells or fewer from the goal, about one time in two between 6 and 14
  cells, and never at 15 cells or more.
- **During large training**, the mean success in the log plateaus around 60% from 200 k steps on
  (0.55, 0.60, 0.63 then 0.56 per 200 k-step block, versus 0.14 over the first 200 k;
  [log](../PPO_logs/maze2d-large-v1/PPO_maze2d-large-v1_log_0.csv)). This is the sparse-reward exploration
  problem that Diffuser aims to get around. On medium, the per-block mean is 1.00 from 600 k steps on.

**Hyperparameter sweep** (on umaze, 5 seeds × 300 k steps). Chosen parameters: batches of 4096 steps,
10 epochs in mini-batches of 64, GAE (λ = 0.95) with bootstrapping at the time limit, `gamma = 0.995`.

Limits:

- The PPO 100-episode evaluations and the sweep were not saved to a file: these
  numbers come from the commit messages of `0d51da8` and `db99591` and from the README of the time. Only the training
  logs are versioned.
- The per-distance breakdown of PPO on large is qualitative and does not follow the same bins as Diffuser
  (see below); a per-distance evaluation of PPO remains to be done.
- A single seed per maze.

## Diffuser on umaze (2,000,000 steps)

The Diffuser code is that of the original repository (`third_party/diffuser/`, original parameters: horizon 128,
64 diffusion steps). Seed 1 everywhere.

Full training on an RTX 2060 (`--steps 2000000 --saves 100`).
[Log](../Diffuser_logs/maze2d-umaze-v1/train_gpu.log). Last versioned checkpoint: `state_1980000.pt`,
written at actual step 1,999,000.

| Training steps | Success | D4RL normalized score (± standard error) | Details |
|---|---|---|---|
| 0 (untrained) | 26% | -0.5 ± 3.3 | [CSV](../Diffuser_logs/maze2d-umaze-v1/eval_step0_seed1.csv) |
| **1,999,000** | **99%** | **110.7 ± 4.1** | [CSV](../Diffuser_logs/maze2d-umaze-v1/eval_step1999000_seed1.csv) |

Paper reference: 113.9 ± 3.1.

- **Untrained** (checkpoint from a separate one-step training run): the controller goes straight toward the goal. Only
  the goal cell, (1, 1), at 15 out of 15, and its neighbor (1, 2), at 11 out of 18, succeed.
- **Trained**: the only failure starts from (3, 1), the farthest cell, at 13 out of 14; the agent stays at the goal there for only 40 steps on average.

## Diffuser on medium and large (499,000 steps)

Training runs on the same card, 500,000 steps each (a quarter of the paper's 2 M), seed 1, one checkpoint every
20,000 steps, original parameters (medium: horizon 256, large: horizon 384; 256 diffusion steps).
Last versioned checkpoint: `state_480000.pt`, written at actual step 499,000.

| Maze | Success | D4RL normalized score (± standard error) | Goal cell | Details |
|---|---|---|---|---|
| `maze2d-medium-v1` | **98%** | **128.6 ± 2.4** | (6, 6) | [CSV](../Diffuser_logs/maze2d-medium-v1/eval_step499000_seed1.csv) |
| `maze2d-large-v1` | **82%** | **123.4 ± 6.3** | (7, 9) | [CSV](../Diffuser_logs/maze2d-large-v1/eval_step499000_seed1.csv) |

Success by distance from start to goal:

| Distance (cells) | medium | large |
|---|---|---|
| 0–4 | 21/21 | 12/15 |
| 5–9 | 70/70 | 36/39 |
| 10–14 | 7/9 | 33/38 |
| 15–19 | — | 1/8 |

**Method**: the start cell is the start position from the CSV (`start_x`, `start_y`) rounded to the nearest
integer (D4RL draws the start at the center of a free cell, within ±0.1). The distance is the length of the shortest
path in cells, from that cell to the goal cell, passing only through adjacent free cells
(up, down, left, right) of the D4RL maze layout (`MEDIUM_MAZE`, `LARGE_MAZE` in
`d4rl/pointmaze/maze_model.py`). Distances are grouped in bins of 5 cells.

- **medium**: the 2 failures both start from (5, 1), 10 cells from the goal.
- **large**: success decreases with distance, and drops to 1 out of 8 at 15 cells or more (7 failures from
  (6, 2), (7, 1) and (5, 2)). Yet 3 failures start 4 cells or fewer from the goal: (6, 8) at 2 cells, (5, 8) at
  3 cells and (5, 9) at 4 cells. They are noted but have not been studied.
- In both mazes, no failed episode touched the goal (`reached` = 0): the agent does not arrive,
  rather than arriving and then leaving.

## Comparison with PPO and the paper

| Maze | PPO 1 M steps | Diffuser (this project) | Diffuser (paper, 2 M steps) |
|---|---|---|---|
| umaze | 100%; 162.4 | 99%; 110.7 ± 4.1 (1,999,000 steps) | 113.9 ± 3.1 |
| medium | 100%; 180.9 | 98%; 128.6 ± 2.4 (499,000 steps) | 121.5 |
| large | 51%; 122.6 | **82%**; 123.4 ± 6.3 (499,000 steps) | 123.0 |

Each cell gives the success rate then the normalized score; the paper reports only the score.

- **With the paper**: at a quarter of the training steps, medium exceeds the paper's score and large matches it,
  within the standard error. umaze, trained to the end, stays within the paper's standard error.
- **With PPO, on large**: Diffuser succeeds 82% versus 51%. It does better mostly far from the goal: PPO
  succeeds only about one time in two between 6 and 14 cells and never at 15 cells or more, whereas Diffuser
  succeeds 69 out of 77 between 5 and 14 cells and 1 out of 8 at 15 cells or more. Near the goal, PPO always succeeds,
  whereas Diffuser fails 3 times out of 15.
- **With PPO, on umaze and medium**: both almost always succeed; PPO gets a much higher
  score.
- Limits: a single seed on each side, Diffuser medium and large at 500 k steps versus 2 M in the paper,
  and a qualitative per-distance breakdown for PPO, without a table.

## Why lead with the success rate

The project's question is whether the agent reaches the goal. The success rate answers it directly;
the normalized score does not:

- The reward is 1 per step spent at the goal. The score therefore mostly measures **how fast** the agent arrives,
  then whether it stays at the goal, and depends heavily on the start distance. It exceeds 100 because D4RL's
  "expert" controller, which serves as the reference, is not optimal.
- **medium**: PPO (180.9) is well ahead of Diffuser (128.6), even though both almost always succeed.
  PPO is trained to maximize exactly this reward, hence to arrive fast. Diffuser, for its part, imitates the
  dataset's trajectories, produced by the D4RL controller (likely explanation, not verified).
- **large**: the scores are almost equal (123.4 versus 122.6), even though Diffuser succeeds in 82% of episodes
  and PPO in 51%. Fast successes near the goal offset the failures in the mean.
- The standard error of the score is large on large (± 6.3), because per-episode scores range from about 0 (failure, -2.5 at the lowest) to 164.

The score is still reported, because it is the paper's only measure: it serves to compare with the paper,
not to compare Diffuser and PPO.

## Plan figures and multimodality

Produced by `script/plot_diffuser_plans.py` with the umaze GPU checkpoint (actual step 1,999,000, seed 1):

- [`plan_vs_executed_step1999000_seed1.png`](../figures/plan_vs_executed_step1999000_seed1.png): plan and
  path actually executed from four cells, including (3, 1);
- [`plan_samples_start3-1_step1999000_seed1.png`](../figures/plan_samples_start3-1_step1999000_seed1.png):
  12 plans sampled with the same start (3, 1) and the same goal, without selection;
- [`denoising_start3-1_step1999000_seed1.png`](../figures/denoising_start3-1_step1999000_seed1.png): one
  plan, from noise (t = 64) to the final plan (t = 0).

What they show: from (3, 1), the 12 plans follow the same corridor, 0.06 cell on average from the mean
plan (0.13 at most). They pass through 4 distinct cell sequences, because 3 plans cut the corner of the central
wall ("touching a wall" in the title).

What they do not show: **no multimodality, and they do not allow concluding that there is none**.
umaze has only one path to the goal: plans that all look alike are expected there. A dedicated
experiment would be needed, on a maze with several paths (medium or large, with a start and a goal chosen
for that): the medium and large figures below are a first look, not that experiment.

The same three figures for medium and large, with the versioned checkpoints `state_480000.pt` (actual step
499,000, seed 1). Each `plan_samples` start has two routes of the same length to the goal around a wall block:

- medium: [`plan_vs_executed`](../figures/maze2d-medium-v1_plan_vs_executed_step499000_seed1.png) from
  (1, 1), (5, 1), (1, 6) and (6, 3): all four reach the goal, with no plan state in a wall.
  [`plan_samples`](../figures/maze2d-medium-v1_plan_samples_start5-1_step499000_seed1.png) from (5, 1), the start
  of both evaluation failures: 6 of the 12 plans go around the central block by the top (row 3), 3 by the bottom
  (row 6) and 3 cut diagonally through the corner of wall cell (5, 2); 8 plans touch a wall, 5 of them only at the
  corner of (3, 1). [`denoising`](../figures/maze2d-medium-v1_denoising_start1-1_step499000_seed1.png) from (1, 1),
  t = 256 to 0.
- large: [`plan_vs_executed`](../figures/maze2d-large-v1_plan_vs_executed_step499000_seed1.png) from (7, 1),
  (1, 1), (1, 8) and (5, 4): (7, 1), the farthest cell (18 cells, 3 failures in the evaluation), fails again: its
  plan has 14 states in a wall and the executed path never reaches the goal; the other three succeed.
  [`plan_samples`](../figures/maze2d-large-v1_plan_samples_start1-8_step499000_seed1.png) from (1, 8): 9 of the
  12 plans take the left route (column 6), 3 the right route (column 10). 4 plans touch a wall, and 2 of them
  go through walls (37 and 49 plan states in a wall). [`denoising`](../figures/maze2d-large-v1_denoising_start7-1_step499000_seed1.png)
  from (7, 1), t = 256 to 0.

So on medium and large, the 12 plans from one start do not all take the same route: the samples cover both
routes to the goal. This is one start per maze and one seed, without a count of how often each route is
executed successfully.

## Training details

All GPU training runs ran on a 6 GB RTX 2060 (6.44 GB according to PyTorch), in WSL, with 8 GB
of RAM. Numbers taken from the logs; throughput is the median of the durations per 100 steps (`t:` column), excluding stalls
and excluding the first line of each epoch.

| Training run | Steps | Horizon | Median throughput | Compute excluding stalls | Peak video memory |
|---|---|---|---|---|---|
| umaze | 2,000,000 | 128 | 20.9 steps/s | 26.2 h | 1.02 GB |
| medium | 500,000 | 256 | 17.0 steps/s | 7.9 h | 1.08 GB |
| large | 500,000 | 384 | 13.2 steps/s | 10.3 h | 1.14 GB |

- **Video memory**: peak reserved by PyTorch (last line of each GPU log). It is not a
  constraint: less than 1.2 GB out of 6.4 GB.
- **Stalls**: 100-step intervals more than 10 times longer than the median, where the run froze and then
  resumed on its own, with no visible effect on the loss.
- **Dataset memory**: the original code allocates `max_n_episodes × max_path_length` rows per field
  (10,000 × 40,000 by default), which exceeds 8 GB of RAM for medium and large. The reduced values lose
  no data, because they stay above what each dataset contains:

  | Maze | Longest segment | `--max_path_length` | Buffer episodes | `--max_n_episodes` |
  |---|---|---|---|---|
  | medium | 13,024 steps | 13,056 | 1,317 | 10,000 (default) |
  | large | 30,470 steps | 30,496 | 1,062 | 1,100 |

  Segments and episodes: `Segmented` and `Finalized replay buffer` lines of the logs.
- **Planning time** (`plan_seconds` column of the CSVs, one plan per episode): on average 0.7 s on umaze,
  3.8 s on medium and 4.5 s on large.

Logs: [umaze](../Diffuser_logs/maze2d-umaze-v1/train_gpu.log),
[medium](../Diffuser_logs/maze2d-medium-v1/train_gpu.log), [large](../Diffuser_logs/maze2d-large-v1/train_gpu.log).

## TensorBoard graphs: meaning of the tags

`script/logs_to_tensorboard.py` creates one run per training run: `diffuser_<maze>_gpu_seed1` and `ppo_*`.

- Read the **STEP** axis, the actual training step: the logs have no timestamps, so the time axes
  are meaningless.
- `train/logged_loss_last_batch_div_by_2` and `train/a0_loss_last_batch`: log values every 100 steps,
  on the last batch only. The first is divided by `gradient_accumulate_every` (2), the second is not.
- `timing/seconds_per_100_steps_excl_stalls_and_epoch_starts`: training speed, with stalls excluded.
- `eval_100ep/success_rate`, `reached_rate`, `normalized_score_mean`, `normalized_score_stderr`: one point per
  100-episode evaluation, placed at the checkpoint's actual step (one per maze, at the end of training).
  umaze step 0 is the **untrained** model, not a checkpoint of the GPU run.
- `train_ppo/episode_reward_window_avg`, `success_rate_window_avg`, `reached_rate_window_avg`: means over the
  episodes of each log interval, exploration noise included. Raw reward, not to be compared with Diffuser's
  normalized scores. `ppo_umaze_log_0_old_params` is the umaze run from before the hyperparameter sweep.

## Known limits

- **A single seed** (1) for each training run, of PPO as of Diffuser, and for each evaluation.
- **umaze has not been evaluated at 499,000 steps**: the comparison at the same number of steps as medium and large remains
  to be done (`test_diffuser.py --epoch 480000`, on the second machine that has the intermediate checkpoints).
- **Large, 15 cells or more**: only 8 episodes, too few to quantify success at this distance.
- **Large, 3 failures 4 cells or fewer from the goal**: noted, not studied.
- **Labels lagging behind actual steps**: `state_<N>.pt` is rewritten every 1000 steps until the next
  label. `state_480000.pt` (medium, large) therefore dates from actual step 499,000, `state_1980000.pt` (umaze) from step
  1,999,000. Evaluations are always named and placed at the actual step.
- **Medium and large at 500 k steps** versus 2 M in the paper: their results say nothing about the effect of
  longer training.
- **PPO**: 100-episode evaluations and sweep not saved to files (see [PPO](#ppo)).
- **PPO evaluation seeding**: the reported PPO numbers come from unseeded evaluation runs, so their start
  positions differ from Diffuser's; a seeded multi-seed evaluation is pending.
- **Multimodality** not measured: only one start per maze and one seed are shown on medium and large (see [Plan figures](#plan-figures-and-multimodality)).
