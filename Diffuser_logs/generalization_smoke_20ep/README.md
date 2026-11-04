# Generalization smoke test (20 episodes, seed 1)

Short end-to-end check of the variable-goal evaluation, not results for the report:

```bash
python script/check_random_goal_env.py                     # all checks passed
python -u script/eval_generalization.py --seeds 1 --episodes 20 --out-root <this folder>
```

- Methods: Diffuser and fixed-goal PPO; goal-conditioned PPO was skipped (not trained yet).
- For a given maze and goal set, both methods got the same goals and starts; every goal was in its set, and no
  start was on its goal cell.
- Kept apart from `Diffuser_logs/<env>/generalization/` and `PPO_logs/<env>/generalization/`: a 20-episode csv
  there would stop the full 100-episode `eval_generalization.py` run.

| Maze | Diffuser train goals | Diffuser held-out goals | Fixed-goal PPO train goals | Fixed-goal PPO held-out goals |
|---|---|---|---|---|
| umaze | 20/20 | 20/20 | 5/20 | 0/20 |
| medium | 19/20 | 20/20 | 1/20 | 0/20 |
| large | 18/20 | 20/20 | 1/20 | 1/20 |

The 5 umaze PPO successes are the 5 episodes whose goal was the D4RL goal it was trained on.
