# Project progress

Where the project stands, as of November 3, 2026. Details and numbers: [results](resultats.md).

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

## In progress

- **Research question 2, new goals**: code implemented, training and evaluation pending (on the better GPU PC).
  - Variable-goal Maze2D (`script/random_goal_env.py`): one goal per episode, from a fixed seeded split of the
    open cells (`script/goal_split.json`, ~75 % train / ~25 % held-out, D4RL goal never held out).
  - PPO is handled by training a goal-conditioned model: `train.py --random_goals` (5 M steps by default), saved
    apart from the fixed-goal model. The fixed-goal PPO is evaluated on new goals as the baseline.
  - `script/eval_generalization.py`: Diffuser (no retraining), fixed-goal PPO and goal-conditioned PPO, train vs
    held-out goals, seeds 1 to 5, 100 episodes each. Commands in the README.
  - Pending: train goal-conditioned PPO on the three mazes, run the evaluation, report the results.

## To do

- **Research question 2, new goals**: train goal-conditioned PPO and run `eval_generalization.py` (see In progress).
- **Research question 3, multimodality**: count routes over many starts and many plans, not one start.
- **Success vs training step** curve, from the saved checkpoints.
- **Large-maze failures**: investigate, especially the farthest start (7, 1).
- **Optional**: more training seeds; resuming an interrupted training.
- **Presentation**: last class, around December 2 (about 20 minutes).
- **Report**: December 9, about 15 pages, with the declaration of AI assistance.
- **Team size**: confirm the 2-person team with the professor (the assignment asks for 3 or 4).
