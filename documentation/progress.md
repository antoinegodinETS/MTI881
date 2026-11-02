# Project progress

Where the project stands, as of November 2, 2026. Details and numbers: [results](resultats.md).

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

- Nothing at the moment.

## To do

- **Research question 2, new goals**:
  - decide how to handle PPO, which was trained on a single fixed goal;
  - write the new-goal evaluation.
- **Research question 3, multimodality**: count routes over many starts and many plans, not one start.
- **Success vs training step** curve, from the saved checkpoints.
- **Large-maze failures**: investigate, especially the farthest start (7, 1).
- **Optional**: more training seeds; resuming an interrupted training.
- **Presentation**: last class, around December 2 (about 20 minutes).
- **Report**: December 9, about 15 pages, with the declaration of AI assistance.
- **Team size**: confirm the 2-person team with the professor (the assignment asks for 3 or 4).
