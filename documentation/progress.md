# Project progress

Where the project stands, as of November 2, 2026. Details and numbers: [results](resultats.md).

## Done

- **PPO baseline**: trained 1 M steps on umaze, medium and large. Parameters chosen by a sweep on umaze
  (5 seeds × 300 k steps).
- **Diffuser**: original code reused in `third_party/diffuser/`, runs on CPU and GPU.
- **Diffuser training** on an RTX 2060: umaze 2 M steps, medium and large 500 k steps each.
- **Results** (100 episodes, seed 1, success = at the goal at the last step):

  | Maze | Diffuser | PPO |
  |---|---|---|
  | umaze | 99% | 100% |
  | medium | 98% | 100% |
  | large | **82%** | 51% (evaluation not seeded) |

- **Plan figures** for all three mazes (`figures/`). On medium and large, the 12 plans from one start
  cover both routes to the goal: a first sign of multimodality.
- **TensorBoard graphs** built from the saved logs.
- **Results document** in English ([resultats.md](resultats.md)).
- **Multi-seed evaluation script** (`script/eval_multiseed.py`): on branch `fm/mti881-multiseed-eval`,
  not yet in `main`.

## In progress

- **5-seed evaluation** of Diffuser and PPO, running on the RTX 2060 PC.
- **Plan figures in English and this file**: branch `fm/mti881-plan-figures`, waiting for review.

## To do

- **Update the results** with the 5-seed numbers.
  - Recheck PPO on large: a seed-1 run gives 61% / 147.2, versus 51% / 122.6 reported.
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
