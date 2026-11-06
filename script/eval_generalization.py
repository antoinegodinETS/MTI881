"""Generalization to new goals (research question 2): Diffuser and PPO on train goals vs held-out goals.

Every episode draws its goal from the train or held-out (test) goals of script/goal_split.json, see
script/random_goal_env.py. A given seed gives the same goals and starts to every method.

Methods:
  diffuser   the versioned Diffuser checkpoints, no retraining: the plan is conditioned on the episode's goal
  ppo        the provided fixed-goal PPO (PPO_<env>_1_0.pth): the baseline never trained for other goals
  ppo_goals  the goal-conditioned PPO of train.py --random_goals (PPO_<env>_goals_1_0.pth), skipped if absent
"""
import os
import sys
import csv
import argparse
import statistics
import subprocess

from eval_multiseed import (ROOT, MAZES, DIFFUSER_EPOCHS, DIFFUSER_LOGBASE, TRAJECTORY_HEADER, env_name, diffuser_step,
                            parse_per_maze, read_csv, mean_std, trajectory_stats, format_trajectory,
                            compare_with_committed)
from random_goal_env import GOAL_SETS, SPLIT_PATH, load_split

SCRIPT = os.path.join(ROOT, "script")
METHODS = ("diffuser", "ppo", "ppo_goals")
PPO_WEIGHTS = {"ppo": "PPO_1_0", "ppo_goals": "PPO_goals_1_0"}


def ppo_weights_path(method, maze):
    model_name = env_name(maze) + ("_goals" if method == "ppo_goals" else "")
    return os.path.join(ROOT, "PPO_preTrained", env_name(maze), "PPO_{}_1_0.pth".format(model_name))


def csv_path(out_root, method, maze, goal_set, seed, step=None):
    # same names as the defaults of test_diffuser.py / test.py with --goals
    if method == "diffuser":
        return os.path.join(out_root, "Diffuser_logs", env_name(maze), "generalization",
                            "eval_step{}_{}_seed{}.csv".format(step, goal_set, seed))
    return os.path.join(out_root, "PPO_logs", env_name(maze), "generalization",
                        "eval_{}_{}_seed{}.csv".format(PPO_WEIGHTS[method], goal_set, seed))


def run_one(method, maze, goal_set, seed, episodes, epoch, out, logbase=DIFFUSER_LOGBASE):
    if method == "diffuser":
        cmd = [sys.executable, os.path.join(SCRIPT, "test_diffuser.py"), "--epoch", epoch, "--logbase", logbase]
    else:
        cmd = [sys.executable, os.path.join(SCRIPT, "test.py"), "--no_render"]
        if method == "ppo_goals":
            cmd += ["--goal_weights"]
    cmd += ["--env", env_name(maze), "--goals", goal_set, "--episodes", str(episodes), "--seed", str(seed)]

    # the evaluator writes a temporary file, renamed once it is complete: an interrupted run leaves no csv
    partial = out + ".partial"
    cmd += ["--out", partial]
    print(">>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    os.replace(partial, out)


def seed_stats(rows):
    return {
        "success": sum(int(row["success"]) for row in rows) / len(rows),
        "reached": sum(int(row["reached"]) for row in rows) / len(rows),
        "score": statistics.mean(float(row["score"]) for row in rows),
    }


def summarize(results, summary_path):
    # results: {(method, maze, goal_set): [(seed, rows), ...]}
    header = ["method", "env", "goal_set", "goal_cells", "seeds", "episodes_per_seed",
              "success_mean", "success_std", "reached_mean", "reached_std", "score_mean", "score_std"] + TRAJECTORY_HEADER
    lines = []
    for (method, maze, goal_set), runs in results.items():
        stats = [seed_stats(rows) for _, rows in runs]
        success = mean_std([s["success"] for s in stats])
        reached = mean_std([s["reached"] for s in stats])
        score = mean_std([s["score"] for s in stats])
        cells = {(row["goal_cell_x"], row["goal_cell_y"]) for _, rows in runs for row in rows}
        lines.append([method, env_name(maze), goal_set, len(cells), " ".join(str(seed) for seed, _ in runs),
                      " ".join(sorted({str(len(rows)) for _, rows in runs})),
                      success[0], success[1], reached[0], reached[1], score[0], score[1]] + trajectory_stats(runs))

    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(lines)

    print("============================================================================================")
    print("mean ± std across seeds; goal set test = held-out goals; goals = distinct goal cells drawn; "
          "trajectory = steps | distance from the start to the goal, successful episodes only")
    print("{:<10} {:<18} {:<6} {:>5} {:>5} {:>8} {:>16} {:>16} {:>18}   {}".format(
        "method", "env", "goals", "cells", "seeds", "episodes", "success (%)", "reached (%)", "normalized score",
        "trajectory"))
    for line in lines:
        print("{:<10} {:<18} {:<6} {:>5} {:>5} {:>8} {:>16} {:>16} {:>18}   {}".format(
            line[0], line[1], line[2], line[3], len(line[4].split()), line[5],
            "{:.1f} ± {:.1f}".format(100 * line[6], 100 * line[7]),
            "{:.1f} ± {:.1f}".format(100 * line[8], 100 * line[9]),
            "{:.1f} ± {:.1f}".format(line[10], line[11]), format_trajectory(line[12:], 1)))
    print("summary saved in : " + summary_path)
    print("============================================================================================")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Diffuser and PPO on train vs held-out goals over several "
                                                 "seeds and aggregate the results (mean ± std across seeds)")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--mazes", nargs="+", choices=MAZES, default=list(MAZES))
    parser.add_argument("--goal-sets", nargs="+", choices=GOAL_SETS, default=list(GOAL_SETS),
                        help="train goals and/or held-out (test) goals of script/goal_split.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=100, help="episodes per seed")
    parser.add_argument("--diffuser-epoch", nargs="+", default=[], metavar="MAZE=N",
                        help="Diffuser checkpoint label per maze, the N of state_N.pt (default: {})".format(
                            " ".join("{}={}".format(m, e) for m, e in DIFFUSER_EPOCHS.items())))
    parser.add_argument("--diffuser-logbase", nargs="+", default=[], metavar="MAZE=FOLDER",
                        help="Diffuser checkpoint folder per maze, laid out as FOLDER/<env>/diffusion/H*_T*/, e.g. "
                             "medium=cluster_runs/medium_steps2000000_seed1 (default: Diffuser_preTrained)")
    parser.add_argument("--out-root", default=ROOT,
                        help="folder that receives Diffuser_logs/<env>/generalization/ and "
                             "PPO_logs/<env>/generalization/ (default: the repo)")
    parser.add_argument("--summary", default=None,
                        help="summary csv (default: <out-root>/Diffuser_logs/generalization_summary.csv)")
    args = parser.parse_args()

    epochs = parse_per_maze(parser, args.diffuser_epoch, "--diffuser-epoch", DIFFUSER_EPOCHS)
    logbases = parse_per_maze(parser, args.diffuser_logbase, "--diffuser-logbase",
                              {maze: DIFFUSER_LOGBASE for maze in MAZES}, os.path.abspath)

    split = load_split()
    print("goal split : {} (version {}, seed {})".format(SPLIT_PATH, split["version"], split["seed"]))

    results = {}
    csvs = []
    for method in args.methods:
        for maze in args.mazes:
            if method != "diffuser" and not os.path.exists(ppo_weights_path(method, maze)):
                print("skipping {} {} : no weights at {} (train them with script/train.py{})".format(
                    method, env_name(maze), ppo_weights_path(method, maze),
                    " --random_goals" if method == "ppo_goals" else ""))
                continue
            step = diffuser_step(maze, epochs[maze], logbases[maze]) if method == "diffuser" else None
            for goal_set in args.goal_sets:
                runs = []
                for seed in args.seeds:
                    out = csv_path(args.out_root, method, maze, goal_set, seed, step)
                    if os.path.exists(out):
                        print("skipping {} {} {} seed {} : {} exists".format(method, env_name(maze), goal_set, seed, out))
                    else:
                        os.makedirs(os.path.dirname(out), exist_ok=True)
                        run_one(method, maze, goal_set, seed, args.episodes, epochs[maze], out, logbases[maze])
                    csvs.append(out)
                    rows = read_csv(out)
                    if len(rows) != args.episodes:
                        sys.exit("{} has {} episodes, not {}: delete it or choose another --out-root".format(
                            out, len(rows), args.episodes))
                    runs.append((seed, rows))
                results[method, maze, goal_set] = runs

    if not results:
        sys.exit("nothing evaluated")
    summarize(results, args.summary or os.path.join(args.out_root, "Diffuser_logs", "generalization_summary.csv"))
    compare_with_committed(csvs, args.out_root)


if __name__ == '__main__':
    main()
