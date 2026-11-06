import os
import sys
import csv
import argparse
import statistics
import subprocess

import torch

# repo root (parent of script/), wherever the script is launched from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "script")

MAZES = ("umaze", "medium", "large")
METHODS = ("diffuser", "ppo")

# Diffuser checkpoints of the reported results: the label N of state_N.pt, not the training step
# (state_1980000.pt was written at step 1 999 000, state_480000.pt at step 499 000, see documentation/resultats.md)
DIFFUSER_EPOCHS = {"umaze": "1980000", "medium": "480000", "large": "480000"}
DIFFUSER_HORIZONS = {"umaze": "H128_T64", "medium": "H256_T256", "large": "H384_T256"}

# PPO weights of the reported results: PPO_preTrained/<env>/PPO_<env>_1_0.pth, loaded by script/test.py
PPO_WEIGHTS = "PPO_1_0"

# folder of the Diffuser checkpoints (--logbase of test_diffuser.py), laid out as <logbase>/<env>/diffusion/H*_T*/
DIFFUSER_LOGBASE = os.path.join(ROOT, "Diffuser_preTrained")


def env_name(maze):
    return "maze2d-{}-v1".format(maze)


def checkpoint_path(maze, epoch, logbase=DIFFUSER_LOGBASE):
    return os.path.join(logbase, env_name(maze), "diffusion", DIFFUSER_HORIZONS[maze], "state_{}.pt".format(epoch))


def diffuser_step(maze, epoch, logbase=DIFFUSER_LOGBASE):
    # real training step stored in the checkpoint: test_diffuser.py names its csv after it
    return torch.load(checkpoint_path(maze, epoch, logbase), map_location="cpu")["step"]


def parse_per_maze(parser, items, option, defaults, convert=str):
    # MAZE=VALUE arguments of --diffuser-epoch / --diffuser-logbase, on top of the defaults
    values = dict(defaults)
    for item in items:
        maze, _, value = item.partition("=")
        if maze not in MAZES or not value:
            parser.error("{} expects MAZE=VALUE with MAZE in {}, got {}".format(option, "/".join(MAZES), item))
        values[maze] = convert(value)
    return values


def csv_path(out_root, method, maze, seed, step=None):
    if method == "diffuser":
        # same name as the default of test_diffuser.py, so the existing seed-1 evaluations are reused
        return os.path.join(out_root, "Diffuser_logs", env_name(maze), "eval_step{}_seed{}.csv".format(step, seed))
    return os.path.join(out_root, "PPO_logs", env_name(maze), "eval_{}_seed{}.csv".format(PPO_WEIGHTS, seed))


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_one(method, maze, seed, episodes, epoch, out, logbase=DIFFUSER_LOGBASE):
    if method == "diffuser":
        cmd = [sys.executable, os.path.join(SCRIPT, "test_diffuser.py"), "--epoch", epoch, "--logbase", logbase]
    else:
        cmd = [sys.executable, os.path.join(SCRIPT, "test.py"), "--no_render"]
    cmd += ["--env", env_name(maze), "--episodes", str(episodes), "--seed", str(seed)]

    # the evaluator writes a temporary file, renamed once it is complete: an interrupted run leaves no csv
    partial = out + ".partial"
    cmd += ["--out", partial]
    print(">>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    os.replace(partial, out)


def seed_stats(rows):
    scores = [float(row["score"]) for row in rows]
    return {
        "success": sum(int(row["success"]) for row in rows) / len(rows),
        "reached": sum(int(row["reached"]) for row in rows) / len(rows),
        "score": statistics.mean(scores),
        # standard error of one evaluation, as in documentation/resultats.md
        "score_se": statistics.stdev(scores) / len(scores) ** 0.5 if len(scores) > 1 else 0.0,
    }


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def trajectory_stats(runs):
    """Trajectory length of the successful episodes, mean ± std across seeds of the per-seed means.

    Returns [successes, steps_mean, steps_std, path_mean, path_std]: steps_to_goal and path_to_goal of
    script/trajectory.py, over the episodes with success = 1 only. Empty values when the csvs predate these
    columns (the committed results) or no episode succeeded.
    """
    rows = [row for _, seed_rows in runs for row in seed_rows]
    if not rows or "steps_to_goal" not in rows[0]:
        return ["", "", "", "", ""]
    steps, paths = [], []
    for _, seed_rows in runs:
        successes = [row for row in seed_rows if int(row["success"])]
        if successes:
            # success implies reached, so steps_to_goal is set for every successful episode
            steps.append(statistics.mean(int(row["steps_to_goal"]) for row in successes))
            paths.append(statistics.mean(float(row["path_to_goal"]) for row in successes))
    if not steps:
        return [0, "", "", "", ""]
    return [sum(int(row["success"]) for row in rows), *mean_std(steps), *mean_std(paths)]


TRAJECTORY_HEADER = ["successes", "steps_to_goal_mean", "steps_to_goal_std", "path_to_goal_mean", "path_to_goal_std"]


def format_trajectory(stats, digits):
    # "mean ± std" of trajectory_stats for the printed tables, "n/a" without the columns or a success
    if stats[1] == "":
        return "n/a"
    return "{:.{d}f} ± {:.{d}f}".format(stats[1], stats[2], d=digits) + " | {:.2f} ± {:.2f}".format(stats[3], stats[4])


def compare_with_committed(paths, out_root):
    # paths: per-episode csvs written under out_root; compares each one with the csv of the same name in the
    # repository (the committed results), episode by episode, on the columns that both share
    if os.path.abspath(out_root) == os.path.abspath(ROOT):
        return
    print("comparison with the committed csvs of the same name, episode by episode (same start / same success / "
          "same reward):")
    for path in paths:
        committed = os.path.join(ROOT, os.path.relpath(path, out_root))
        if not os.path.exists(committed):
            print("  {} : no committed csv".format(os.path.relpath(path, out_root)))
            continue
        new, old = read_csv(path), read_csv(committed)
        pairs = list(zip(new, old))
        starts = sum(a["start_x"] == b["start_x"] and a["start_y"] == b["start_y"] for a, b in pairs)
        success = sum(a["success"] == b["success"] for a, b in pairs)
        reward = sum(float(a["reward"]) == float(b["reward"]) for a, b in pairs)
        print("  {} : starts {}/{n}, success {}/{n}, reward {}/{n}".format(
            os.path.relpath(path, out_root), starts, success, reward, n=len(pairs)))


def summarize(results, summary_path):
    # results: {(method, maze): [(seed, rows), ...]}
    header = ["method", "env", "seeds", "episodes_per_seed",
              "success_mean", "success_std", "reached_mean", "reached_std",
              "score_mean", "score_std", "score_se_mean"] + TRAJECTORY_HEADER
    lines = []
    for (method, maze), runs in results.items():
        stats = [seed_stats(rows) for _, rows in runs]
        success = mean_std([s["success"] for s in stats])
        reached = mean_std([s["reached"] for s in stats])
        score = mean_std([s["score"] for s in stats])
        lines.append([method, env_name(maze), " ".join(str(seed) for seed, _ in runs),
                      " ".join(sorted({str(len(rows)) for _, rows in runs})),
                      success[0], success[1], reached[0], reached[1],
                      score[0], score[1], statistics.mean(s["score_se"] for s in stats)] + trajectory_stats(runs))

    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(lines)

    print("============================================================================================")
    print("mean ± std across seeds; score SE = mean of the per-seed standard errors; trajectory = steps | "
          "distance from the start to the goal, successful episodes only")
    print("{:<9} {:<18} {:>5} {:>8} {:>18} {:>18} {:>9}   {}".format(
        "method", "env", "seeds", "episodes", "success (%)", "normalized score", "score SE", "trajectory"))
    for line in lines:
        print("{:<9} {:<18} {:>5} {:>8} {:>18} {:>18} {:>9}   {}".format(
            line[0], line[1], len(line[2].split()), line[3],
            "{:.1f} ± {:.1f}".format(100 * line[4], 100 * line[5]),
            "{:.1f} ± {:.1f}".format(line[8], line[9]),
            "{:.1f}".format(line[10]), format_trajectory(line[11:], 1)))
    print("summary saved in : " + summary_path)
    print("============================================================================================")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained Diffuser and PPO models on several seeds and "
                                                 "aggregate the results (mean ± std across seeds)")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--mazes", nargs="+", choices=MAZES, default=list(MAZES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=100, help="episodes per seed")
    parser.add_argument("--diffuser-epoch", nargs="+", default=[], metavar="MAZE=N",
                        help="Diffuser checkpoint label per maze, the N of state_N.pt (default: {})".format(
                            " ".join("{}={}".format(m, e) for m, e in DIFFUSER_EPOCHS.items())))
    parser.add_argument("--diffuser-logbase", nargs="+", default=[], metavar="MAZE=FOLDER",
                        help="Diffuser checkpoint folder per maze, laid out as FOLDER/<env>/diffusion/H*_T*/, e.g. "
                             "medium=cluster_runs/medium_steps2000000_seed1 (default: Diffuser_preTrained)")
    parser.add_argument("--out-root", default=ROOT,
                        help="folder that receives Diffuser_logs/<env>/ and PPO_logs/<env>/ (default: the repo)")
    parser.add_argument("--summary", default=None,
                        help="summary csv (default: <out-root>/Diffuser_logs/multiseed_summary.csv)")
    args = parser.parse_args()

    epochs = parse_per_maze(parser, args.diffuser_epoch, "--diffuser-epoch", DIFFUSER_EPOCHS)
    logbases = parse_per_maze(parser, args.diffuser_logbase, "--diffuser-logbase",
                              {maze: DIFFUSER_LOGBASE for maze in MAZES}, os.path.abspath)

    results = {}
    csvs = []
    for method in args.methods:
        for maze in args.mazes:
            step = diffuser_step(maze, epochs[maze], logbases[maze]) if method == "diffuser" else None
            runs = []
            for seed in args.seeds:
                out = csv_path(args.out_root, method, maze, seed, step)
                if os.path.exists(out):
                    print("skipping {} {} seed {} : {} exists".format(method, env_name(maze), seed, out))
                else:
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    run_one(method, maze, seed, args.episodes, epochs[maze], out, logbases[maze])
                csvs.append(out)
                rows = read_csv(out)
                if len(rows) != args.episodes:
                    sys.exit("{} has {} episodes, not {}: delete it or choose another --out-root".format(
                        out, len(rows), args.episodes))
                runs.append((seed, rows))
            results[method, maze] = runs

    summarize(results, args.summary or os.path.join(args.out_root, "Diffuser_logs", "multiseed_summary.csv"))
    compare_with_committed(csvs, args.out_root)


if __name__ == '__main__':
    main()
