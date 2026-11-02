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


def env_name(maze):
    return "maze2d-{}-v1".format(maze)


def diffuser_step(maze, epoch):
    # real training step stored in the checkpoint: test_diffuser.py names its csv after it
    path = os.path.join(ROOT, "Diffuser_preTrained", env_name(maze), "diffusion", DIFFUSER_HORIZONS[maze],
                        "state_{}.pt".format(epoch))
    return torch.load(path, map_location="cpu")["step"]


def csv_path(out_root, method, maze, seed, step=None):
    if method == "diffuser":
        # same name as the default of test_diffuser.py, so the existing seed-1 evaluations are reused
        return os.path.join(out_root, "Diffuser_logs", env_name(maze), "eval_step{}_seed{}.csv".format(step, seed))
    return os.path.join(out_root, "PPO_logs", env_name(maze), "eval_{}_seed{}.csv".format(PPO_WEIGHTS, seed))


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_one(method, maze, seed, episodes, epoch, out):
    if method == "diffuser":
        cmd = [sys.executable, os.path.join(SCRIPT, "test_diffuser.py"), "--epoch", epoch]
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


def summarize(results, summary_path):
    # results: {(method, maze): [(seed, rows), ...]}
    header = ["method", "env", "seeds", "episodes_per_seed",
              "success_mean", "success_std", "reached_mean", "reached_std",
              "score_mean", "score_std", "score_se_mean"]
    lines = []
    for (method, maze), runs in results.items():
        stats = [seed_stats(rows) for _, rows in runs]
        success = mean_std([s["success"] for s in stats])
        reached = mean_std([s["reached"] for s in stats])
        score = mean_std([s["score"] for s in stats])
        lines.append([method, env_name(maze), " ".join(str(seed) for seed, _ in runs),
                      " ".join(sorted({str(len(rows)) for _, rows in runs})),
                      success[0], success[1], reached[0], reached[1],
                      score[0], score[1], statistics.mean(s["score_se"] for s in stats)])

    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(lines)

    print("============================================================================================")
    print("mean ± std across seeds; score SE = mean of the per-seed standard errors")
    print("{:<9} {:<18} {:>5} {:>8} {:>18} {:>18} {:>9}".format(
        "method", "env", "seeds", "episodes", "success (%)", "normalized score", "score SE"))
    for line in lines:
        print("{:<9} {:<18} {:>5} {:>8} {:>18} {:>18} {:>9}".format(
            line[0], line[1], len(line[2].split()), line[3],
            "{:.1f} ± {:.1f}".format(100 * line[4], 100 * line[5]),
            "{:.1f} ± {:.1f}".format(line[8], line[9]),
            "{:.1f}".format(line[10])))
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
    parser.add_argument("--out-root", default=ROOT,
                        help="folder that receives Diffuser_logs/<env>/ and PPO_logs/<env>/ (default: the repo)")
    parser.add_argument("--summary", default=None,
                        help="summary csv (default: <out-root>/Diffuser_logs/multiseed_summary.csv)")
    args = parser.parse_args()

    epochs = dict(DIFFUSER_EPOCHS)
    for item in args.diffuser_epoch:
        maze, _, epoch = item.partition("=")
        if maze not in MAZES or not epoch:
            parser.error("--diffuser-epoch expects MAZE=N with MAZE in {}, got {}".format("/".join(MAZES), item))
        epochs[maze] = epoch

    results = {}
    for method in args.methods:
        for maze in args.mazes:
            step = diffuser_step(maze, epochs[maze]) if method == "diffuser" else None
            runs = []
            for seed in args.seeds:
                out = csv_path(args.out_root, method, maze, seed, step)
                if os.path.exists(out):
                    print("skipping {} {} seed {} : {} exists".format(method, env_name(maze), seed, out))
                else:
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    run_one(method, maze, seed, args.episodes, epochs[maze], out)
                rows = read_csv(out)
                if len(rows) != args.episodes:
                    sys.exit("{} has {} episodes, not {}: delete it or choose another --out-root".format(
                        out, len(rows), args.episodes))
                runs.append((seed, rows))
            results[method, maze] = runs

    summarize(results, args.summary or os.path.join(args.out_root, "Diffuser_logs", "multiseed_summary.csv"))


if __name__ == '__main__':
    main()
