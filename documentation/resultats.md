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
  evaluation covers 100 episodes. The main results use seeds 1 to 5; the detailed tables and the figures below use seed 1 only.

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
| Diffuser | 86 | 90 | 82 | 80 | 80 |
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
  [Success by distance](#success-by-distance-seed-1)).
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

## Diffuser 2,000,000 steps on medium and large (Rorqual)

The medium and large runs were redone to the paper's 2,000,000 steps on the Alliance cluster Rorqual
(`cluster/train_diffuser.sh`, [cluster README](../cluster/README.md)): seed 1, original parameters
(medium: horizon 256, large: horizon 384; 256 diffusion steps), one checkpoint label every 20,000 steps
(`--saves 100`). Last checkpoint used: `state_1980000.pt`, written at actual step 1,999,000. These checkpoints are
not versioned in the repository (the medium and large weights in `Diffuser_preTrained/` are from an earlier, shorter
run that these results do not use); how to evaluate them is in the [cluster README](../cluster/README.md#8-back-to-the-pc).

- **GPU**: one H100 1g.10gb MIG slice per run, the slice chosen by the benchmark (see
  [Training details](#training-details)), submitted as a chain of 24 h chunks (`--array=1-2%1 --time=24:00:00`).
- **Duration**: medium completed its 2,000,000 steps in 17 h 18 min; large finished about 2 h after medium, in the
  same kind of job. These durations come from the cluster job records: the Rorqual training logs are not in the
  repository.
- **First submission**: every chunk failed after 4 s, because the virtualenv had been built by the earlier version
  of `cluster/setup.sh`, before the virtualenv marker existed, and `env.sh` does not activate a virtualenv without
  that marker. Running `bash cluster/setup.sh` again fixed it (the case the cluster README describes).

Evaluation with seed 1, 100 episodes (5-seed results in [Main results](#main-results-5-evaluation-seeds)):

| Maze | Success | D4RL normalized score (± standard error) | Goal cell | Details |
|---|---|---|---|---|
| `maze2d-medium-v1` | **99%** | **124.7 ± 2.6** | (6, 6) | [CSV](../Diffuser_logs/maze2d-medium-v1/eval_step1999000_seed1.csv) |
| `maze2d-large-v1` | **86%** | **127.9 ± 5.7** | (7, 9) | [CSV](../Diffuser_logs/maze2d-large-v1/eval_step1999000_seed1.csv) |

### Success by distance (seed 1)

Success by distance from start to goal, seed 1 (the same 100 starts for Diffuser and PPO):

| Distance (cells) | Diffuser medium | PPO medium | Diffuser large | PPO large |
|---|---|---|---|---|
| 0–4 | 21/21 | 21/21 | 14/15 | 15/15 |
| 5–9 | 69/70 | 70/70 | 34/39 | 22/39 |
| 10–14 | 9/9 | 9/9 | 36/38 | 24/38 |
| 15–19 | — | — | 2/8 | 0/8 |

**Method**: the start cell is the start position from the CSV (`start_x`, `start_y`) rounded to the nearest
integer (D4RL draws the start at the center of a free cell, within ±0.1). The distance is the length of the shortest
path in cells, from that cell to the goal cell, passing only through adjacent free cells
(up, down, left, right) of the D4RL maze layout (`MEDIUM_MAZE`, `LARGE_MAZE` in
`d4rl/pointmaze/maze_model.py`). Distances are grouped in bins of 5 cells.

- **medium**: the only failure starts from (6, 1), 9 cells from the goal.
- **large**: success is lowest at 15 cells or more, 2 out of 8: the 6 failures there all start from the two farthest
  cells, (6, 2) at 16 cells and (7, 1) at 18 cells (3 out of 3 each), while both starts from (5, 2), at 15 cells,
  succeed. Of the other 8 failures, 7 are spread over 6 start cells between 7 and 11 cells from the goal ((1, 10)
  twice), and one starts near the goal, from (7, 10), 1 cell away. That one is noted but has not been studied.
- In both mazes, no failed episode touched the goal (`reached` = 0): the agent does not arrive,
  rather than arriving and then leaving. The same holds for PPO's seed-1 failures on large.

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
  points, and large matches it (123.4 versus 123.0).
- **With PPO, on large**: Diffuser succeeds more on every seed (83.6% versus 60.0%). On seed 1 (86% versus 61%,
  [Success by distance](#success-by-distance-seed-1)), Diffuser does better mostly between 5 and 14 cells from the
  goal, 70 out of 77 versus 46 out of 77. Near the goal (4 cells or fewer), PPO always succeeds and Diffuser fails
  once out of 15; at 15 cells or more, Diffuser succeeds 2 times out of 8 and PPO never.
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
not to compare Diffuser and PPO. How fast each method arrives is now measured directly: see
[Trajectory length](#trajectory-length-5-evaluation-seeds).

## Trajectory length (5 evaluation seeds)

Steps and distance from the start to the goal, fixed D4RL goal. The committed evaluation CSVs predate these
measures, so the 5-seed evaluation of [Main results](#main-results-5-evaluation-seeds) was run again on the RTX 2060
PC into `trajectory_eval/` (`script/eval_multiseed.py --out-root trajectory_eval`, command in the
[README](../README.md#trajectory-length)): same models (Diffuser 2 M steps, actual step 1,999,000; fixed-goal PPO
1 M steps), seeds 1 to 5, 100 episodes per seed. Two new columns per episode:

- `steps_to_goal`: first step at which the agent is at the goal (the criterion of `reached`);
- `path_to_goal`: distance travelled up to that step (sum of the position displacements, in maze cells).

**Reproducibility of the rerun**: the script compares each new CSV with the committed CSV of the same name, episode by
episode ([log](../trajectory_eval/multiseed_eval.log)). All 30 CSVs have the same 100 starts. 29 of them match
exactly (success and reward of every episode). The exception is umaze Diffuser seed 1: same starts, 98 of 100
episodes with the same success, 21 with the same reward. The success count is unchanged (99 of 100): the
committed run failed episode 95 and succeeded episode 64, the rerun the opposite. The committed CSV was made on another
device, and CUDA and the CPU draw different diffusion noise (see the README). The 5-seed score of umaze Diffuser
moves from 111.5 ± 2.2 to 111.7 ± 2.1 (mean standard error 3.8 to 3.7); every other number of
[Main results](#main-results-5-evaluation-seeds) is unchanged.

**Successful episodes of each method** ([summary](../trajectory_eval/Diffuser_logs/multiseed_summary.csv)), mean ± std
across seeds of the per-seed means:

| Maze | Diffuser successes | Diffuser steps | Diffuser distance | PPO successes | PPO steps | PPO distance |
|---|---|---|---|---|---|---|
| umaze | 498 | 112.9 ± 4.9 | 2.79 ± 0.10 | 500 | 52.6 ± 2.4 | 2.16 ± 0.12 |
| medium | 491 | 239.5 ± 6.4 | 7.24 ± 0.18 | 500 | 112.2 ± 4.4 | 5.17 ± 0.19 |
| large | 418 | 391.7 ± 6.1 | 11.77 ± 0.16 | 300 | 138.3 ± 4.6 | 6.42 ± 0.22 |

Successes are out of 500 episodes (5 seeds × 100). Each method's mean covers only its own successful episodes,
so on large the two means do not cover the same starts: Diffuser succeeds from 418 starts and PPO from 300.

**Paired comparison, episodes both methods solve** (same maze, seed and episode index, hence the same start; both
succeed). Mean ± std across seeds of the per-seed means; "PPO / Diffuser" is the per-seed ratio of the two means:

| Maze | Paired episodes | Diffuser steps | PPO steps | PPO / Diffuser steps | Diffuser distance | PPO distance | PPO / Diffuser distance |
|---|---|---|---|---|---|---|---|
| umaze | 498 | 112.9 ± 4.9 | 52.4 ± 2.6 | 0.46 ± 0.01 | 2.79 ± 0.10 | 2.15 ± 0.12 | 0.77 ± 0.03 |
| medium | 491 | 239.5 ± 6.4 | 111.3 ± 3.9 | 0.47 ± 0.02 | 7.24 ± 0.18 | 5.12 ± 0.16 | 0.71 ± 0.02 |
| large | 261 | 376.1 ± 5.2 | 139.4 ± 7.9 | 0.37 ± 0.02 | 11.48 ± 0.35 | 6.49 ± 0.43 | 0.56 ± 0.02 |

Paired episodes per seed (1 to 5): umaze 99, 100, 100, 100, 99; medium 99, 100, 97, 97, 98; large 57, 52, 49, 50,
53. On umaze and medium every Diffuser success is also a PPO success, so the pairs are Diffuser's successes. On large,
157 episodes are solved by Diffuser only and 39 by PPO only (over the 5 seeds).

- **PPO arrives in fewer steps**: about half of Diffuser's on umaze and medium (0.46 and 0.47) and about a third on
  large (0.37), on the same starts. Per episode, PPO takes fewer steps in 439 of 498 pairs on umaze, 476 of 491 on
  medium and 254 of 261 on large.
- **PPO also takes a shorter path**: 0.77, 0.71 and 0.56 times Diffuser's distance, shorter in 379 of 498, 467 of
  491 and 255 of 261 pairs. The step ratio is lower than the distance ratio on every maze: PPO also moves farther per
  step.
- **Large, effect of the pairing**: restricting to the paired starts lowers Diffuser's mean from 391.7 to 376.1
  steps and from 11.77 to 11.48 cells, and leaves PPO's almost unchanged (138.3 to 139.4 steps). The 157 episodes
  that only Diffuser solves take it 417.3 steps on average (pooled over the seeds), longer than the shared ones. On
  the shared starts, PPO still takes 0.37 times Diffuser's steps.
- This fits [Why lead with the success rate](#why-lead-with-the-success-rate): the score counts the steps spent at
  the goal, and PPO gets there sooner. Why Diffuser is slower (its plans imitate the D4RL controller's trajectories,
  or its controller follows the plan slowly) has not been studied.
- One trained model per method and maze: the seeds vary only the starts.

Files: per-episode CSVs `trajectory_eval/Diffuser_logs/<env>/eval_step1999000_seed<N>.csv` and
`trajectory_eval/PPO_logs/<env>/eval_PPO_1_0_seed<N>.csv`. The paired numbers are computed from these CSVs; no script
in the repository prints them.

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
umaze has only one path to the goal: plans that all look alike are expected there. The medium and large figures
below are a first look; the count over many starts is in [Route counts](#route-counts-over-many-starts).

The same three figures for medium and large, with the 2 M-step Rorqual checkpoints `state_1980000.pt` (actual step
1,999,000, seed 1). The start cells are fixed in the script. Each `plan_samples` start has two routes of the same
length to the goal around a wall block:

- medium: [`plan_vs_executed`](../figures/maze2d-medium-v1_plan_vs_executed_step1999000_seed1.png) from
  (1, 1), (5, 1), (1, 6) and (6, 3), with no plan state in a wall: (1, 1), (1, 6) and (6, 3) reach the goal;
  (5, 1) fails: its plan goes around the central block by the top (row 3), but the executed path stops after
  its first turn, next to the central block, and never reaches the goal.
  [`plan_samples`](../figures/maze2d-medium-v1_plan_samples_start5-1_step1999000_seed1.png) from (5, 1): most
  of the 12 plans go around the central block by the top (row 3), some by the bottom (row 6, through (6, 1)), and
  at least one cuts diagonally from (4, 2) to (5, 3); they form 4 distinct cell sequences, and none touches a wall.
  [`denoising`](../figures/maze2d-medium-v1_denoising_start1-1_step1999000_seed1.png) from (1, 1), t = 256 to 0.
- large: [`plan_vs_executed`](../figures/maze2d-large-v1_plan_vs_executed_step1999000_seed1.png) from (7, 1),
  (1, 1), (1, 8) and (5, 4): (7, 1), the farthest cell (18 cells, 3 failures of 3 in the seed-1 evaluation), fails
  again: its plan has 48 states in a wall and the executed path never reaches the goal; the other three succeed,
  (1, 8) with 15 plan states in a wall.
  [`plan_samples`](../figures/maze2d-large-v1_plan_samples_start1-8_step1999000_seed1.png) from (1, 8): most of
  the 12 plans take the left route (column 6); one takes the right route (column 10), one heads left, turns back
  and goes down column 9, and one detours toward column 4 before rejoining the left route. They
  form 4 distinct cell sequences; 3 plans touch a wall.
  [`denoising`](../figures/maze2d-large-v1_denoising_start7-1_step1999000_seed1.png) from (7, 1), t = 256 to 0.

So on medium and large, the 12 plans from one start do not all take the same route: the samples cover both
routes to the goal, the left route of large much more often than the right one. This is one start per maze; the
count below repeats it from every start that has two routes.

### Route counts over many starts

`script/count_routes.py` (how to run: [README](../README.md#route-counts-multimodality)), 2 M-step checkpoints
(actual step 1,999,000), seed 1, 40 plans per start, on this PC's CPU (9 min for medium, 33 min for large). Per-start
counts: `Diffuser_logs/<env>/routes_step1999000_seed1.csv` and `PPO_logs/<env>/routes_PPO_1_0_std0.45_seed1.csv`;
run log: `Diffuser_logs/routes_eval.log`; figures:
[`medium`](../figures/maze2d-medium-v1_routes_step1999000_seed1.png),
[`large`](../figures/maze2d-large-v1_routes_step1999000_seed1.png).

**Routes.** A route is a way around the wall blocks: two paths take the same route when one can be bent into the
other without crossing a wall (a homotopy class). Only the wall blocks that do not touch the outer wall can split
paths: medium has one (the central block (4, 3)–(5, 2)), large three (the block (2, 2)–(2, 3), the L-shaped block
from (2, 7) to (4, 9), and the one-cell pillar (2, 9)); umaze has none, so it has a single route and is left out.
Each of these blocks gets a vertical cut up to the next wall; the route of a path is the sequence of cuts it
crosses (with direction, a crossing undone right away cancels), read on the cells the path goes through. A start is
a **two-route start** when at least two routes reach the D4RL goal with a length (in cell steps) at most the
shortest path plus a tolerance. The run uses a tolerance of 6 steps, and the summaries are given for 0 (equal
length), 2, 4 and 6 from the same run.

**Classifying a path.** The positions are resampled every 0.05 cell and turned into cells. A path that enters a
wall cell and comes out next to where it went in only clips a corner (the wall cells are ignored); any other wall
crossing, including a diagonal step between two wall cells that touch by a corner, puts the path in
*through a wall*. A path on a route that is not a candidate of its start (a longer detour, a loop) would be
*other*: there were none. Cell convention: D4RL builds wall (i, j) at world (i + 1, j + 1) and the ball at
(1.2, 1.2) plus its observed position, so the cell of an observed position is round(position + 0.2). The plan
figures above round without the 0.2 shift (the upstream renderer's display convention), which put some physical
PPO positions inside walls; with the shift, no PPO path touches a wall. The run log also gives the summaries
without the shift: the Diffuser start counts below are unchanged and the mean minority fractions move by 0.012 at
most; PPO loses its one two-route start on large, (2, 1), because 5 of its paths there then fall in a wall cell.

**Methods.** Diffuser: 40 plans per start, sampled in one batch from one start state, as the plan figures, with the
evaluation's planning parameters. PPO (fixed-goal weights, 1 M steps): 40 stochastic episodes per start from the
**same start state**, actions drawn from the policy's Gaussian with std 0.45, the exploration noise of its last
250 k training steps; the executed path is cut at its first step at the goal and an episode that never reaches the
goal is *no goal*. The greedy policy (the one evaluated everywhere else) is deterministic by construction: one
route per start; it is run once per start and its route is in the CSV.

**Validation against the plan figures** (same seed, same 12 plans): from (5, 1) on medium the classifier finds
7 plans by the top, 4 by the bottom and 1 through a wall, the plan that cuts diagonally from (4, 2) to (5, 3),
between the two wall cells of the central block. From (1, 8) on large: 9 on the left route (column 6), including
the detour toward column 4, and 2 through a wall: the plan that goes down column 9 through the pillar (2, 9) and
the block (4, 9), and the plan drawn as the right route, which with the 0.2 shift passes through the pillar (2, 9)
instead of above it.

**Results.** Minority fraction = 1 − share of the most used route, over the paths on a candidate route (0 = always
the same route, 0.5 = an even split of two routes):

| Maze, tolerance | two-route starts | Diffuser: starts with ≥ 2 routes used | ≥ 2 routes at ≥ 10% each | mean minority fraction | PPO stochastic: same three columns |
|---|---|---|---|---|---|
| medium, 0 | 1 | 1 | 1 | 0.105 | 0 / 0 / 0.000 |
| medium, 2 | 3 | 1 | 1 | 0.035 | 0 / 0 / 0.000 |
| medium, 4 | 5 | 1 | 1 | 0.021 | 0 / 0 / 0.000 |
| medium, 6 | 11 | 1 | 1 | 0.010 | 0 / 0 / 0.000 |
| large, 0 | 2 | 2 | 1 | 0.080 | 0 / 0 / 0.000 (1 of the 2 starts never reaches the goal) |
| large, 2 | 7 | 4 | 3 | 0.134 | 1 / 1 / 0.083 |
| large, 4 | 18 | 7 | 6 | 0.108 | 1 / 1 / 0.042 |
| large, 6 | 23 | 9 (39%) | 8 (35%) | 0.106 | 1 / 1 / 0.030 |

- **medium**: Diffuser uses two routes from one start only, (5, 1), the only start with two routes of equal length:
  34 plans by the top, 4 by the bottom, 2 through a wall. From the 10 other starts, where the second route is 2 to 6
  steps longer, all 400 plans take the shorter route. PPO takes one route from every start, stochastic or not: from
  (5, 1) all 40 episodes and the greedy policy go by the top.
- **large**: Diffuser uses at least two routes from 9 of the 23 starts: 8 in the upper right (rows 1 to 3,
  columns 6 to 10), where the L-shaped block and the pillar leave routes of close length, for example (1, 7) with
  16 / 5 / 17 plans on its three routes and (3, 8) with 14 / 18 / 3, and (1, 1), 32 / 5 on the two sides of the block
  (2, 2)–(2, 3). The 14 other starts use one route: the 12 of the left half, plus (2, 6) and (2, 8). Diffuser does
  not always take the shortest route: from (2, 8), 39 of 40 plans take the left route (12 steps) rather than the
  direct one (10 steps), and from (1, 8) 39 of 40 take the left one of three equal routes. 111 of the 920 plans go through a wall, 78 of them from the three far starts
  (6, 2), (7, 1) and (7, 2), the region where Diffuser fails in the evaluation.
  PPO reaches the goal from 11 of the 23 starts (no episode reaches it from the 12 others, the whole upper right
  included, consistent with its 60% success on large); from 10 of these 11 it always takes the same route; the
  exception is (2, 1), where 15 of 40 episodes reach the goal, 5 by one side of the block (2, 2)–(2, 3) and 10 by
  the other (the greedy policy never reaches it from there). PPO's minority fraction is averaged over the starts
  where it reaches the goal.

So Diffuser does sample several routes when they have about the same length, and PPO, with the same starts and its
own exploration noise, almost never does. The effect is limited: Diffuser keeps one dominant route at most starts
(mean minority fraction about 0.1 on large, 0.01 to 0.1 on medium), it only splits where the lengths are equal or
close, and the two-route starts are few (1 on medium, 2 on large at equal length). This is one trained model per
method, one seed, and plans rather than executed paths for Diffuser; whether a plan's route is also the route
executed was not counted.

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
  [Success by distance](#success-by-distance-seed-1): (7, 9) ranks 8th of the 46 open cells by mean distance to the open cells (8.9 cells versus 7.8 on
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

## Sample efficiency

Success rate against training steps, fixed D4RL goal for Diffuser and fixed-goal PPO, produced by
`script/eval_sample_efficiency.py --every 100000` on the RTX 2060 PC (command in the
[README](../README.md#sample-efficiency)). One figure per maze:
[umaze](../figures/maze2d-umaze-v1_sample_efficiency.png), [medium](../figures/maze2d-medium-v1_sample_efficiency.png),
[large](../figures/maze2d-large-v1_sample_efficiency.png).

The two methods do not count the same steps, and the figures put them on two separate panels with their own x axis:

- **Diffuser steps** are gradient steps on the offline D4RL dataset: the model never interacts with the maze during
  training. Each checkpoint is evaluated like the final one (greedy plan, 100 episodes), on **seed 1 only**, and
  there is one training run per maze: the curves carry no spread, and with 100 episodes a success rate of about 85%
  has a standard error of about 3.6 points.
- **PPO steps** are environment interactions. Its curve is the success of its training episodes, exploration noise
  included, read from the committed training logs (no new evaluation), averaged over bins of 50,000 steps. A
  diamond on the figure marks the greedy evaluation of the final weights (5 seeds, from the committed CSVs; on
  the training goals for goal-conditioned PPO).

So the curves say how each method's success evolves with its own training, not which method needs fewer steps.

**Diffuser**, success of each checkpoint, seed 1, 100 episodes (`Diffuser_logs/<env>/sample_efficiency.csv`). The
column is the checkpoint label; the actual step is 19,000 higher (label 0 of umaze: actual step 19,000; the last
label, 1,980,000: actual step 1,999,000, the checkpoint of the main results):

| Label (k steps) | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | 1100 | 1200 | 1300 | 1400 | 1500 | 1600 | 1700 | 1800 | 1900 | 1980 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| umaze | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 97 | 99 | 99 | 100 | 100 | 98 | 100 | 99 | 100 | 97 | 99 | 99 |
| medium | — | 98 | 98 | 98 | 99 | 99 | 97 | 99 | 99 | 99 | 99 | 98 | 99 | 99 | 97 | 99 | 99 | 99 | 99 | 99 | 99 |
| large | — | 72 | 78 | 82 | 80 | 82 | 83 | 84 | 83 | 87 | 88 | 82 | 88 | 89 | **90** | 89 | 88 | 87 | 89 | 87 | 86 |

(Success in %. The medium and large runs have no label-0 checkpoint among those evaluated.)

- **umaze and medium are at their ceiling from the first checkpoint**: umaze 97% to 100% from actual step 19,000 on
  (the untrained model succeeds 26%, see [Diffuser on umaze](#diffuser-on-umaze-2000000-steps)), medium 97% to 99%
  from actual step 119,000 on. The variations are a few episodes out of 100.
- **large keeps improving up to about 1 M steps**: 72% at actual step 119,000, 78% to 84% between 219,000 and
  819,000, 87% and 88% at 919,000 and 1,019,000. From 1,219,000 on it stays between 86% and 90% (maximum 90% at
  1,419,000; 86% for the last checkpoint). The dip to 82% at 1,119,000 is a single checkpoint.
- The last checkpoint gives the same success as the seed-1 evaluation of the main results (99%, 99%, 86%).

**PPO**, success of the training episodes (exploration noise included), per 50,000-step bin
(`PPO_logs/<env>/sample_efficiency.csv`):

- **Fixed-goal PPO** (D4RL goal, 1 M steps; the umaze run is `PPO_maze2d-umaze-v1_log_1.csv`, the one of the provided
  weights): umaze goes from 47% (0–50 k) to 89% (100–150 k) and stays at 100% from 150 k steps on. Medium reaches
  85% at 150–200 k, stays between 76% and 88% until 500 k, then 99% (500–550 k) and 100% from 550 k on. Large is at
  0% over the first 50 k and 3% at 50–100 k, then rises to about 50% by 200 k and fluctuates between 47% and 78% per
  bin up to 1 M steps (50% over the last bin). Its greedy evaluation of the final weights (60.0% over 5 seeds) is in
  that range.
- **Goal-conditioned PPO** (a new training goal every episode, 5 M steps): umaze rises from 39% to 100% at 500 k and
  stays at 100% until 2.25 M, then collapses to 10% to 70% per bin (see
  [Goal-conditioned PPO training](#goal-conditioned-ppo-training)). Medium is at 12% over the first bin, around 50% to
  60% by 100 k, then 50% to 76% per bin up to 5 M steps without a trend. Large is at 0% to 11% over the first 200 k,
  31% to 44% from 200 k to 350 k, then 18% to 71% per bin, mostly 40% to 55%, up to 5 M steps. This curve is on random training
  goals, not on the D4RL goal: it is not the task of the Diffuser panel.

Files: [log](../Diffuser_logs/sample_efficiency_eval.log), per-checkpoint CSVs
`Diffuser_logs/<env>/sample_efficiency/state<N>_seed1.csv`.

## Training details

The umaze Diffuser training run ran on a 6 GB RTX 2060 (6.44 GB according to PyTorch), in WSL, with
8 GB of RAM; the medium and large runs ran on Rorqual (below). Numbers taken from the log; throughput is the median of the durations per 100 steps (`t:` column), excluding stalls
and excluding the first line of each epoch.

| Training run | Steps | Horizon | Median throughput | Compute excluding stalls | Peak video memory |
|---|---|---|---|---|---|
| umaze | 2,000,000 | 128 | 20.9 steps/s | 26.2 h | 1.02 GB |

- **Cluster benchmark** (Rorqual, H100 MIG slices, `cluster/bench_diffuser.sh`, 3000 steps per maze), steps/s
  for umaze / medium / large: 1g.10gb 34.9 / 32.6 / 29.2, 2g.20gb 39.2 / 38.7 / 36.6, 3g.40gb 38.0 / 38.3 / 37.8;
  peak video memory 0.26 / 0.35 / 0.44 GB. On the 1g.10gb slice a 2,000,000-step run takes 15.9 / 17.0 / 19.0 h.
  The 2M-step medium and large runs use that slice: medium took 17 h 18 min, large finished about 2 h later (see
  [Diffuser 2,000,000 steps on medium and large](#diffuser-2000000-steps-on-medium-and-large-rorqual)).
- **Video memory**: peak reserved by PyTorch (last line of the GPU log). It is not a
  constraint: 1.02 GB out of 6.4 GB.
- **Stalls**: 100-step intervals more than 10 times longer than the median, where the run froze and then
  resumed on its own, with no visible effect on the loss.
- **Dataset memory**: the original code allocates `max_n_episodes × max_path_length` rows per field
  (10,000 × 40,000 by default), which exceeds 8 GB of RAM for medium and large. The reduced values (also used by the Rorqual runs) lose
  no data, because they stay above what each dataset contains:

  | Maze | Longest segment | `--max_path_length` | Buffer episodes | `--max_n_episodes` |
  |---|---|---|---|---|
  | medium | 13,024 steps | 13,056 | 1,317 | 10,000 (default) |
  | large | 30,470 steps | 30,496 | 1,062 | 1,100 |

  Segments and episodes: `Segmented` and `Finalized replay buffer` lines printed when the dataset is loaded.
- **Planning time** (`plan_seconds` column of the CSVs, one plan per episode): about 1.9 s on medium and large
  in every seed-1 to seed-5 evaluation, and 0.7 s on umaze for seed 1, about 0.5 s for seeds 2 to 5. One large
  seed-2 episode is excluded: its plan took 1,612 s, a stall.

Log: [umaze](../Diffuser_logs/maze2d-umaze-v1/train_gpu.log); the Rorqual training logs of medium and large are not in
the repository.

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
- **Seed-1 detail**: the tables by distance, the failure analysis and the figures use evaluation seed 1 only.
- **Large, 15 cells or more**: only 8 episodes in the seed-1 table, too few to quantify success at this distance.
- **Large, failure 1 cell from the goal** (from (7, 10), seed 1): noted, not studied.
- **Labels lagging behind actual steps**: `state_<N>.pt` is rewritten every 1000 steps until the next
  label. `state_1980000.pt` (all three runs) therefore dates from actual step 1,999,000. Evaluations are always named and placed at the actual step.
- **2 M-step medium and large checkpoints not versioned**: the medium and large weights in `Diffuser_preTrained/`
  are from an earlier, shorter run that these results do not use; the Rorqual training logs are not in the
  repository either.
- **PPO sweep** not saved to files (see [PPO](#ppo)).
- **Goal-conditioned PPO on umaze**: the evaluated weights are the final ones of a run whose training success
  collapsed after 2.2 M steps (see [Goal-conditioned PPO training](#goal-conditioned-ppo-training)).
- **Diffuser large, fixed goal versus random goals** (83.6% versus 90.6–92.4%): the cause is not identified; the
  farther-goal hypothesis is not verified and distance alone does not explain the gap
  (see [Generalization to new goals](#generalization-to-new-goals-5-evaluation-seeds)).
- **Sample efficiency of Diffuser on one evaluation seed**: each checkpoint is evaluated on seed 1 only, 100
  episodes, and there is one training run per maze (see [Sample efficiency](#sample-efficiency)).
- **Multimodality**: counted from every two-route start but with one seed, one trained model per method and 40
  samples per start; few starts have two routes of equal length (1 on medium, 2 on large), and the Diffuser count
  is on plans, not on executed paths (see [Route counts](#route-counts-over-many-starts)).
