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
- **± std across seeds**: sample standard deviation of the 5 per-seed values (success rate or mean score).
- **Actual step**: training step at which the checkpoint was written, displayed by `test_diffuser.py`. It differs from
  the label of the `state_<N>.pt` file (see [Known limits](#known-limits)).
- **Evaluation seed**: it fixes the start positions (and the goals, with moving goals). Diffuser
  (`test_diffuser.py --seed N`) and PPO (`test.py --seed N`) get the same starts for a given maze and seed. Every
  evaluation covers 100 episodes, except the 20-episode smoke test. The
  main results use seeds 1 to 5; the detailed tables and the figures below use seed 1 only.

## Main results (5 evaluation seeds)

Provided or cluster-trained weights of each method (one trained model per method and maze), evaluated with seeds
1 to 5, 100 episodes per seed, by `script/eval_multiseed.py` on the RTX 2060 PC. Diffuser is at 2,000,000 training
steps on all three mazes (actual step 1,999,000; umaze trained on the RTX 2060, medium and large on Rorqual, see
[Diffuser 2,000,000 steps on medium and large](#diffuser-2000000-steps-on-medium-and-large-rorqual)). PPO: 1 M steps
on each maze. Mean ± std across seeds:

| Maze | Diffuser success | PPO success | Diffuser score | PPO score |
|---|---|---|---|---|
| umaze | 99.6% ± 0.5 | **100.0% ± 0.0** | 111.5 ± 2.2 | **162.7 ± 1.7** |
| medium | 98.2% ± 1.3 | **100.0% ± 0.0** | 127.0 ± 1.8 | **180.0 ± 1.7** |
| large | **83.6% ± 4.3** | 60.0% ± 3.2 | 123.4 ± 8.4 | **145.6 ± 8.0** |

Mean of the per-seed standard errors of the score: Diffuser 3.8, 2.5 and 6.0, PPO 2.1, 1.8 and 12.3 (umaze,
medium, large).

Successes on large, seeds 1 to 5 (out of 100):

| Seed | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Diffuser 2 M | 86 | 90 | 82 | 80 | 80 |
| Diffuser 500 k | 82 | 80 | 76 | 76 | 71 |
| PPO | 61 | 58 | 59 | 57 | 65 |

- **Success on large**: Diffuser beats PPO on every seed, 83.6% versus 60.0% on average.
- **Success on umaze and medium**: PPO succeeds in every episode and so matches or beats Diffuser, which fails 2
  of 500 episodes on umaze and 9 of 500 on medium.
- **Normalized score**: PPO is higher on all three mazes, on large too, even though it succeeds less often there
  (see [Why lead with the success rate](#why-lead-with-the-success-rate)).
- **What the spread covers**: only the evaluation starts. There is one trained model per method and maze, so
  these numbers say nothing about the variation between training runs.

Files: [summary](../Diffuser_logs/multiseed_summary_2M.csv), [log](../Diffuser_logs/multiseed_eval_2M.log), per-episode
CSVs `Diffuser_logs/<env>/eval_step1999000_seed<N>.csv` and `PPO_logs/<env>/eval_PPO_1_0_seed<N>.csv`.

### Diffuser 500 k versus 2 M steps

Same seeds, episodes and starts; the 500 k-step medium and large checkpoints (actual step 499,000) are the
versioned `state_480000.pt`. umaze has only the 2 M-step model, so it is the same evaluation in both columns:

| Maze | Success 500 k | Success 2 M | Score 500 k | Score 2 M |
|---|---|---|---|---|
| umaze | — | 99.6% ± 0.5 | — | 111.5 ± 2.2 |
| medium | 97.6% ± 0.9 | 98.2% ± 1.3 | 128.4 ± 1.1 | 127.0 ± 1.8 |
| large | 77.0% ± 4.2 | **83.6% ± 4.3** | 114.4 ± 8.8 | **123.4 ± 8.4** |

- **large**: the longer training helps, +6.6 points of success, higher on every seed (above), and +9.0 points
  of score.
- **medium**: no clear change (+0.6 point of success, −1.4 of score, both within one std across seeds); it was
  already near its ceiling at 500 k steps.
- One training run per maze and step count: the gain on large is a single pair of runs, not an average over
  training seeds.

500 k-step files: [summary](../Diffuser_logs/multiseed_summary.csv), [log](../Diffuser_logs/multiseed_eval.log),
`Diffuser_logs/<env>/eval_step499000_seed<N>.csv`.

## PPO

Provided models (`PPO_preTrained/<env>/PPO_<env>_1_0.pth`), 1 M steps each, seed 1, default parameters of
`train.py`. Evaluation without exploration noise, 100 episodes with seed 1 (5-seed results above):

| Maze | Success | D4RL normalized score (± standard error) | Details | Video |
|---|---|---|---|---|
| `maze2d-umaze-v1` | **100%** | **165.2 ± 2.3** | [CSV](../PPO_logs/maze2d-umaze-v1/eval_PPO_1_0_seed1.csv) | [GIF](../video/PPO_maze2d-umaze-v1.gif) |
| `maze2d-medium-v1` | **100%** | **180.5 ± 1.8** | [CSV](../PPO_logs/maze2d-medium-v1/eval_PPO_1_0_seed1.csv) | [GIF](../video/PPO_maze2d-medium-v1.gif) |
| `maze2d-large-v1` | **61%** | **147.2 ± 12.2** | [CSV](../PPO_logs/maze2d-large-v1/eval_PPO_1_0_seed1.csv) | [GIF](../video/PPO_maze2d-large-v1.gif) |

- **umaze, medium**: the agent reaches the goal and stays there from every start cell.
- **large**: succeeds from every start 4 cells or fewer from the goal, 46 times out of 77 between 5 and 14
  cells, and never at 15 cells or more (seed-1 table by distance in
  [Diffuser on medium and large](#diffuser-on-medium-and-large-499000-steps)).
- **During large training**, the mean success in the log plateaus around 60% from 200 k steps on
  (0.55, 0.60, 0.63 then 0.56 per 200 k-step block, versus 0.14 over the first 200 k;
  [log](../PPO_logs/maze2d-large-v1/PPO_maze2d-large-v1_log_0.csv)). This is the sparse-reward exploration
  problem that Diffuser aims to get around. On medium, the per-block mean is 1.00 from 600 k steps on.

**Hyperparameter sweep** (on umaze, 5 seeds × 300 k steps). Chosen parameters: batches of 4096 steps,
10 epochs in mini-batches of 64, GAE (λ = 0.95) with bootstrapping at the time limit, `gamma = 0.995`.

Limits:

- The sweep was not saved to a file: its numbers come from the commit messages of `0d51da8` and `db99591` and
  from the README of the time.
- The first PPO evaluations (umaze 162.4, medium 180.9, large 51% and 122.6) were not seeded, so their starts
  differ from Diffuser's; they are replaced by the seeded evaluations above.
- A single training seed per maze.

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

Seed 1 only; 5-seed results of these checkpoints in [Diffuser 500 k versus 2 M steps](#diffuser-500-k-versus-2-m-steps).

Success by distance from start to goal, seed 1 (the same 100 starts for Diffuser and PPO):

| Distance (cells) | Diffuser medium | PPO medium | Diffuser large | PPO large |
|---|---|---|---|---|
| 0–4 | 21/21 | 21/21 | 12/15 | 15/15 |
| 5–9 | 70/70 | 70/70 | 36/39 | 22/39 |
| 10–14 | 7/9 | 9/9 | 33/38 | 24/38 |
| 15–19 | — | — | 1/8 | 0/8 |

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
  rather than arriving and then leaving. The same holds for PPO's seed-1 failures on large.

## Diffuser 2,000,000 steps on medium and large (Rorqual)

The medium and large runs were redone to the paper's 2,000,000 steps on the Alliance cluster Rorqual
(`cluster/train_diffuser.sh`, [cluster README](../cluster/README.md)): seed 1, the same original parameters as the
500 k runs (medium: horizon 256, large: horizon 384; 256 diffusion steps), one checkpoint label every 20,000 steps
(`--saves 100`). Last checkpoint used: `state_1980000.pt`, written at actual step 1,999,000. These 2 M-step
checkpoints are not versioned in the repository (the versioned medium and large weights stay the 500 k ones);
how to evaluate them is in the [cluster README](../cluster/README.md#8-back-to-the-pc).

- **GPU**: one H100 1g.10gb MIG slice per run, the slice chosen by the benchmark (see
  [Training details](#training-details)), submitted as a chain of 24 h chunks (`--array=1-2%1 --time=24:00:00`).
- **Duration**: medium completed its 2,000,000 steps in 17 h 18 min; large finished about 2 h after medium, in the
  same kind of job. These durations come from the cluster job records: the Rorqual training logs are not in the
  repository.
- **First submission**: every chunk failed after 4 s, because the virtualenv had been built by the earlier version
  of `cluster/setup.sh`, before the virtualenv marker existed, and `env.sh` does not activate a virtualenv without
  that marker. Running `bash cluster/setup.sh` again fixed it (the case the cluster README describes).

Evaluation with seed 1, 100 episodes (5-seed results in [Main results](#main-results-5-evaluation-seeds)):

| Maze | Success | D4RL normalized score (± standard error) | Details |
|---|---|---|---|
| `maze2d-medium-v1` | **99%** | **124.7 ± 2.6** | [CSV](../Diffuser_logs/maze2d-medium-v1/eval_step1999000_seed1.csv) |
| `maze2d-large-v1` | **86%** | **127.9 ± 5.7** | [CSV](../Diffuser_logs/maze2d-large-v1/eval_step1999000_seed1.csv) |

## Comparison with PPO and the paper

5 evaluation seeds, mean ± std across seeds; Diffuser at 2,000,000 training steps (actual step 1,999,000) on every
maze, like the paper:

| Maze | PPO 1 M steps | Diffuser (this project, 2 M steps) | Diffuser (paper, 2 M steps) |
|---|---|---|---|
| umaze | 100.0%; 162.7 ± 1.7 | 99.6%; 111.5 ± 2.2 | 113.9 ± 3.1 |
| medium | 100.0%; 180.0 ± 1.7 | 98.2%; 127.0 ± 1.8 | 121.5 |
| large | 60.0%; 145.6 ± 8.0 | **83.6%**; 123.4 ± 8.4 | 123.0 |

Each cell gives the success rate then the normalized score; the paper reports only the score.

- **With the paper**: umaze stays within the paper's standard error, medium exceeds the paper's score by 5.5
  points, and large matches it (123.4 versus 123.0). At 500 k steps, large was 8.6 points below
  (114.4 ± 8.8, see [Diffuser 500 k versus 2 M steps](#diffuser-500-k-versus-2-m-steps)).
- **With PPO, on large**: Diffuser succeeds more on every seed (83.6% versus 60.0%). The seed-1 analysis by distance
  below is at 500 k steps (82% versus 61%): Diffuser does better mostly between 5 and 14 cells from the goal, 69
  out of 77 versus 46 out of 77. Near the goal, PPO always succeeds, whereas Diffuser fails 3 times out of 15; at
  15 cells or more, both almost always fail.
- **With PPO, on umaze and medium**: PPO succeeds in every episode, Diffuser almost always; PPO gets a much higher
  score.
- Limits: one trained model per method and maze (the seeds vary only the evaluation starts).

## Why lead with the success rate

The project's question is whether the agent reaches the goal. The success rate answers it directly;
the normalized score does not:

- The reward is 1 per step spent at the goal. The score therefore mostly measures **how fast** the agent arrives,
  then whether it stays at the goal, and depends heavily on the start distance. It exceeds 100 because D4RL's
  "expert" controller, which serves as the reference, is not optimal.
- **medium**: PPO (180.0) is well ahead of Diffuser (127.0), even though both almost always succeed.
  PPO is trained to maximize exactly this reward, hence to arrive fast. Diffuser, for its part, imitates the
  dataset's trajectories, produced by the D4RL controller (likely explanation, not verified).
- **large**: PPO's score is higher (145.6 versus 123.4), even though Diffuser succeeds in 83.6% of episodes and PPO
  in 60%. PPO's fast successes offset its failures in the mean.
- The standard error of the score is large on large (Diffuser 6.0, PPO 12.3 on average per seed), because
  per-episode scores range from about 0 (failure) to well above 100 (fast success).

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

## Generalization to new goals (5 evaluation seeds)

Research question 2. `script/eval_generalization.py` on the RTX 2060 PC, seeds 1 to 5, 100 episodes per seed, maze
and goal set. Each episode draws its goal from the training (`train`) or held-out (`test`) goals of
`script/goal_split.json` (method in the [README](../README.md#generalization-to-new-goals)); every goal cell of each
set was drawn at least once. A given seed gives the same goals and starts to every method.

- **Diffuser**: not retrained; the 2 M-step checkpoints of the fixed-goal results (actual step 1,999,000 on all three
  mazes), each plan conditioned on the episode's goal.
- **Fixed-goal PPO**: the 1 M-step model of the fixed-goal results, never trained for other goals.
- **Goal-conditioned PPO**: 5 M steps on the training goals, seed 1 (see
  [Goal-conditioned PPO training](#goal-conditioned-ppo-training)); it never saw a held-out goal.

Success, mean ± std across seeds:

| Maze | Diffuser train | Diffuser held-out | Goal-cond. PPO train | Goal-cond. PPO held-out | Fixed-goal PPO train | Fixed-goal PPO held-out |
|---|---|---|---|---|---|---|
| umaze | **100.0% ± 0.0** | **100.0% ± 0.0** | 46.4% ± 6.5 | 46.6% ± 7.3 | 22.2% ± 6.1 | 0.0% ± 0.0 |
| medium | **94.8% ± 2.6** | **98.0% ± 1.0** | 64.8% ± 2.9 | 65.2% ± 10.8 | 6.0% ± 2.4 | 0.0% ± 0.0 |
| large | **92.4% ± 2.6** | **90.6% ± 2.5** | 50.4% ± 4.3 | 53.4% ± 3.9 | 3.8% ± 0.8 | 3.2% ± 1.5 |

Goal cells per set (train / held-out): umaze 5 / 2, medium 19 / 7, large 34 / 12.

- **Diffuser reaches held-out goals as well as training goals**: 90.6% to 100% on held-out goals, within 3.2
  points of its training-goal rate on each maze (higher on medium, lower on large), and well ahead of both PPO variants on every maze and
  goal set.
- **Goal-conditioned PPO also generalizes**: its held-out rate equals its training-goal rate on each maze (46.6
  versus 46.4, 65.2 versus 64.8, 53.4 versus 50.4), but it tops out at 46% to 65%. On umaze the evaluated weights
  are those of a run whose training success collapsed (see below), so umaze understates what this method can reach.
- **Fixed-goal PPO fails on held-out goals** (0% to 3.2%). On umaze and medium all its training-goal successes
  (111 and 30 episodes over the 5 seeds) are episodes whose goal is its D4RL goal, a training goal; on large, 7 of
  its 19. It still touches the goal in 11% to 43% of episodes (`reached`) without
  stopping there.
- **Diffuser on large scores higher with random goals than with the fixed D4RL goal**: 92.4% (train) and 90.6%
  (held-out) versus 83.6% for the D4RL goal (same checkpoint, same seeds;
  [Main results](#main-results-5-evaluation-seeds)). **Hypothesis, not verified**: the D4RL goal (7, 9) is among
  the farthest cells. Measured facts that bear on it, with the shortest-path distance of the table in
  [Diffuser on medium and large](#diffuser-on-medium-and-large-499000-steps): (7, 9) ranks 8th of the 46 open cells by mean distance to the open cells (8.9 cells versus 7.8 on
  average), and the fixed-goal episodes start 8.9 cells from the goal on average, versus 7.5 (train) and 7.6
  (held-out) with random goals. But at equal distance the fixed goal still does worse: 65/74 (0–4 cells) and
  167/202 (5–9 cells) for the D4RL goal, versus 259/266 and 410/421 for the random goals of both sets. So distance
  alone does not explain the gap; the cause is not identified.
- One trained model per method and maze: the seeds vary only the goals and starts.
- The normalized score uses D4RL's reference returns for the D4RL goal, so it is not reported here; it is in the
  summary.

Files: [summary](../Diffuser_logs/generalization_summary.csv), [log](../Diffuser_logs/generalization_eval.log),
per-episode CSVs `Diffuser_logs/<env>/generalization/eval_step1999000_<train|test>_seed<N>.csv`,
`PPO_logs/<env>/generalization/eval_PPO_1_0_<train|test>_seed<N>.csv` (fixed-goal) and
`eval_PPO_goals_1_0_<train|test>_seed<N>.csv` (goal-conditioned).

## Goal-conditioned PPO training

`train.py --random_goals`, 5,000,000 steps per maze, seed 1, the hyperparameters of the fixed-goal run, a new
training goal every episode. The three runs ran at the same time on the RTX 2060 PC, about 8 h 55 min each
([logs](../PPO_logs/): `train_goals_<maze>.log`). Weights: `PPO_preTrained/<env>/PPO_<env>_goals_1_0.pth`, written
every 100,000 steps and overwritten each time, so only the final (5 M-step) weights exist.

Mean success during training (`success_rate` of `PPO_logs/<env>/random_goals/PPO_<env>_goals_log_0.csv`, exploration
noise included), per 500 k-step block:

| Steps (M) | 0–0.5 | 0.5–1 | 1–1.5 | 1.5–2 | 2–2.5 | 2.5–3 | 3–3.5 | 3.5–4 | 4–4.5 | 4.5–5 |
|---|---|---|---|---|---|---|---|---|---|---|
| umaze | 0.81 | **1.00** | **1.00** | **1.00** | 0.80 | 0.49 | 0.48 | 0.50 | 0.31 | 0.49 |
| medium | 0.56 | 0.63 | 0.68 | 0.62 | 0.62 | 0.63 | 0.64 | 0.65 | 0.64 | 0.68 |
| large | 0.25 | 0.41 | 0.45 | 0.48 | 0.44 | 0.41 | 0.48 | 0.47 | 0.45 | 0.51 |

- **umaze collapse**: per 100 k-step block the training success is 1.00 from 0.5 M to 2.2 M steps, then drops
  (0.85 at 2.2–2.3 M, 0.55 at 2.3–2.4 M) and stays around 0.5, down to 0.13 at 4.2–4.3 M. Only the final weights
  are saved, so the evaluated umaze model is the collapsed one; its evaluation (46.4% on training goals) is close
  to the end-of-training rate. The collapse starts as the scheduled exploration std approaches its minimum (0.6,
  minus 0.05 every 250 k steps, down to 0.1 at 2.5 M steps); the cause has not been studied.
- **medium and large** plateau early, around 0.6–0.7 and 0.4–0.5 from 0.5 M steps on, without collapse; these
  plateaus are in line with the evaluated 65% and 50–53%.
- A retrain of umaze stopped at about 1.5 M steps would give weights from the 100% plateau (optional to-do in
  [progress](progress.md)).

## Generalization to new goals: earlier smoke test (20 episodes, 1 seed)

**Earlier check, superseded by the 5-seed results above**: an end-to-end check of the moving-goal evaluation
(`script/eval_generalization.py --seeds 1 --episodes 20`), 20 episodes per maze and goal set, evaluation seed 1.
Each episode draws its goal from the train or held-out goals of `script/goal_split.json` (method in the
[README](../README.md#generalization-to-new-goals)). Diffuser is not retrained (versioned checkpoints, conditioned
on the episode's goal); PPO is the fixed-goal model, never trained for other goals. Goal-conditioned PPO was not
trained yet. Both methods got the same goals and starts. Successes out of 20:

| Maze | Diffuser train goals | Diffuser held-out goals | Fixed-goal PPO train goals | Fixed-goal PPO held-out goals |
|---|---|---|---|---|
| umaze | 20/20 | 20/20 | 5/20 | 0/20 |
| medium | 19/20 | 20/20 | 1/20 | 0/20 |
| large | 18/20 | 20/20 | 1/20 | 1/20 |

- Diffuser succeeds in 117 of 120 episodes; all 60 held-out-goal episodes succeed.
- Fixed-goal PPO mostly fails: its 5 umaze successes are the 5 episodes whose goal was its D4RL training goal.
- Too few episodes and a single seed to compare the goal sets. Diffuser medium and large used the 500 k-step
  checkpoints here, the 2 M-step ones in the 5-seed results.

Files: [summary](../Diffuser_logs/generalization_smoke_20ep/generalization_summary.csv),
[README of the run](../Diffuser_logs/generalization_smoke_20ep/README.md), per-episode CSVs under
`Diffuser_logs/generalization_smoke_20ep/`.

## Training details

The Diffuser training runs of this table ran on a 6 GB RTX 2060 (6.44 GB according to PyTorch), in WSL, with
8 GB of RAM; the 2 M-step medium and large runs ran on Rorqual (below). Numbers taken from the logs; throughput is the median of the durations per 100 steps (`t:` column), excluding stalls
and excluding the first line of each epoch.

| Training run | Steps | Horizon | Median throughput | Compute excluding stalls | Peak video memory |
|---|---|---|---|---|---|
| umaze | 2,000,000 | 128 | 20.9 steps/s | 26.2 h | 1.02 GB |
| medium | 500,000 | 256 | 17.0 steps/s | 7.9 h | 1.08 GB |
| large | 500,000 | 384 | 13.2 steps/s | 10.3 h | 1.14 GB |

- **Cluster benchmark** (Rorqual, H100 MIG slices, `cluster/bench_diffuser.sh`, 3000 steps per maze), steps/s
  for umaze / medium / large: 1g.10gb 34.9 / 32.6 / 29.2, 2g.20gb 39.2 / 38.7 / 36.6, 3g.40gb 38.0 / 38.3 / 37.8;
  peak video memory 0.26 / 0.35 / 0.44 GB. On the 1g.10gb slice a 2,000,000-step run takes 15.9 / 17.0 / 19.0 h.
  The 2M-step medium and large runs use that slice: medium took 17 h 18 min, large finished about 2 h later (see
  [Diffuser 2,000,000 steps on medium and large](#diffuser-2000000-steps-on-medium-and-large-rorqual)).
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
  3.8 s on medium and 4.5 s on large in the seed-1 evaluations; about 0.5 s, 1.9 s and 1.9 s in the seed 2 to 5
  evaluations of `eval_multiseed.py`; about 1.9 s on medium and large with the 2 M-step checkpoints (seed 1).

Logs: [umaze](../Diffuser_logs/maze2d-umaze-v1/train_gpu.log),
[medium](../Diffuser_logs/maze2d-medium-v1/train_gpu.log), [large](../Diffuser_logs/maze2d-large-v1/train_gpu.log).

## TensorBoard graphs: meaning of the tags

`script/logs_to_tensorboard.py` creates one run per training run: `diffuser_<maze>_gpu_seed1` and `ppo_*`
(`ppo_goals_<maze>_log_<n>` for goal-conditioned PPO, same tags).

- Read the **STEP** axis, the actual training step: the logs have no timestamps, so the time axes
  are meaningless.
- `train/logged_loss_last_batch_div_by_2` and `train/a0_loss_last_batch`: log values every 100 steps,
  on the last batch only. The first is divided by `gradient_accumulate_every` (2), the second is not.
- `timing/seconds_per_100_steps_excl_stalls_and_epoch_starts`: training speed, with stalls excluded.
- `eval_100ep/success_rate`, `reached_rate`, `normalized_score_mean`, `normalized_score_stderr`: one point per
  100-episode evaluation, placed at the checkpoint's actual step (one per maze, at the end of training). Seeds
  other than 1 go under `eval_100ep_seed<N>/`.
  umaze step 0 is the **untrained** model, not a checkpoint of the GPU run.
- `train_ppo/episode_reward_window_avg`, `success_rate_window_avg`, `reached_rate_window_avg`: means over the
  episodes of each log interval, exploration noise included. Raw reward, not to be compared with Diffuser's
  normalized scores. `ppo_umaze_log_0_old_params` is the umaze run from before the hyperparameter sweep.

## Known limits

- **A single training seed** (1) for each training run, of PPO as of Diffuser: the 5 evaluation seeds vary only
  the start positions (and the goals, for generalization), not the trained model.
- **Seed-1 detail**: the tables by distance, the failure analysis and the figures use evaluation seed 1 only, and
  the 500 k-step medium and large checkpoints.
- **umaze has not been evaluated at 499,000 steps**: the comparison at the same number of steps as medium and large remains
  to be done (`test_diffuser.py --epoch 480000`, on the second machine that has the intermediate checkpoints).
- **Large, 15 cells or more**: only 8 episodes in the seed-1 table, too few to quantify success at this distance.
- **Large, 3 failures 4 cells or fewer from the goal**: noted, not studied.
- **Labels lagging behind actual steps**: `state_<N>.pt` is rewritten every 1000 steps until the next
  label. `state_480000.pt` (medium, large, 500 k runs) therefore dates from actual step 499,000, `state_1980000.pt`
  (all three 2 M runs) from step 1,999,000. Evaluations are always named and placed at the actual step.
- **2 M-step medium and large checkpoints not versioned**: only the 500 k ones are in `Diffuser_preTrained/`;
  the Rorqual training logs are not in the repository either.
- **PPO sweep** not saved to files (see [PPO](#ppo)).
- **Goal-conditioned PPO on umaze**: the evaluated weights are the final ones of a run whose training success
  collapsed after 2.2 M steps (see [Goal-conditioned PPO training](#goal-conditioned-ppo-training)).
- **Diffuser large, fixed goal versus random goals** (83.6% versus 90.6–92.4%): the cause is not identified; the
  farther-goal hypothesis is not verified and distance alone does not explain the gap
  (see [Generalization to new goals](#generalization-to-new-goals-5-evaluation-seeds)).
- **Multimodality** not measured: only one start per maze and one seed are shown on medium and large (see [Plan figures](#plan-figures-and-multimodality)).
