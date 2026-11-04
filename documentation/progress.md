# Project progress

Where the project stands, as of November 4, 2026. Details and numbers: [results](resultats.md).

## Done

- **PPO baseline**: trained 1 M steps on umaze, medium and large. Parameters chosen by a sweep on umaze
  (5 seeds × 300 k steps).
- **Diffuser**: original code reused in `third_party/diffuser/`, runs on CPU and GPU.
- **Diffuser training** on an RTX 2060: umaze 2 M steps, medium and large 500 k steps each.
- **5-seed evaluation** of Diffuser and PPO (`script/eval_multiseed.py`, run on the RTX 2060 PC): seeds 1 to 5,
  100 episodes each, same start positions for both methods. Results updated in [resultats.md](resultats.md).
  Success = at the goal at the last step, mean ± std across seeds:

  | Maze | Diffuser | PPO |
  |---|---|---|
  | umaze | 99.6% ± 0.5 | 100.0% ± 0.0 |
  | medium | 97.6% ± 0.9 | 100.0% ± 0.0 |
  | large | **77.0% ± 4.2** | 60.0% ± 3.2 |

  Diffuser beats PPO on large on every seed; PPO has the higher normalized score on all three mazes. The seeds
  vary only the evaluation starts: one trained model per method and maze.

- **Plan figures** for all three mazes (`figures/`). On medium and large, the 12 plans from one start
  cover both routes to the goal: a first sign of multimodality.
- **TensorBoard graphs** built from the saved logs.
- **Results document** in English ([resultats.md](resultats.md)).
- **Moving-goal Maze2D** for research question 2 (`script/random_goal_env.py`): one goal per episode, from a
  fixed seeded split of the open cells (`script/goal_split.json`, ~75 % train / ~25 % held-out, D4RL goal never
  held out). Goal-conditioned PPO training (`train.py --random_goals`, 5 M steps by default, saved apart from
  the fixed-goal model) and `script/eval_generalization.py` (Diffuser, fixed-goal PPO, goal-conditioned PPO;
  train vs held-out goals) are implemented. Commands in the README.
- **Moving-goal smoke test** (20 episodes, seed 1, `Diffuser_logs/generalization_smoke_20ep/`): Diffuser 18 to
  20/20 on train and held-out goals, fixed-goal PPO 0 to 5/20. Preliminary, see [resultats.md](resultats.md).
- **Alliance cluster setup** (`cluster/`, [cluster README](../cluster/README.md)): Python 3.10 fix in the
  Diffuser code, resumable training (`--resume`, optimizer state in the checkpoints), chained 24 h Slurm jobs.
  Setup completed on Rorqual on November 4; the GPU check passed on an H100 1g.10gb slice (~31 steps/s on umaze).

## Decisions (November 4)

- **Multi2D dropped**: the multi-goal map variant promised in the proposal is not done; the moving-goal mazes
  answer the generalization question.
- **Sample efficiency** = success rate against training steps, for both methods.

## In progress

- **Diffuser 2,000,000 steps on medium and large** on Rorqual (umaze already has 2 M), being submitted as
  `--array=1-2%1 --time=24:00:00` on the H100 1g.10gb slice. The benchmarks chose it: the cheapest slice, 29 to
  35 steps/s, so each 2M run fits in one 24 h job (2g and 3g only reach 37 to 39 steps/s).
- **Goal-conditioned PPO training** on the three mazes, on the RTX PC.

## To do

- **Research question 2, new goals**: run `eval_generalization.py` (seeds 1 to 5, 100 episodes) once
  goal-conditioned PPO is trained, and report the results.
- **Sample efficiency**: success rate against training steps for Diffuser (saved checkpoints) and PPO.
- **Research question 3, multimodality**: count routes over many starts and many plans, not one start.
- **Trajectory length** (promised in the proposal): steps from the start to the goal for Diffuser and PPO, per
  maze, on the same seeds and starts. The evaluation CSVs do not record it; the closest proxy is episode length
  minus `reward` (steps spent at the goal), exact only for episodes that never leave the goal once there.
- **Large-maze failures**: investigate, especially the farthest start (7, 1).
- **Optional**: more training seeds.
- **Presentation**: last class, around December 2 (about 20 minutes).
- **Report**: December 9, about 15 pages, with the declaration of AI assistance.
