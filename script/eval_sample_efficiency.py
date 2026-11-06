"""Sample efficiency: success rate against training steps, for Diffuser and PPO, one figure per maze.

Diffuser: every checkpoint state_N.pt of a run folder is evaluated with script/test_diffuser.py (fixed D4RL goal,
same seeds and starts as the other evaluations). Its steps are gradient steps on the offline D4RL dataset: the
model never interacts with the environment during training.

PPO: the success rate comes from the committed training logs (no new evaluation). Its steps are environment
interactions, and the logged success is that of the training episodes, with exploration noise, while the
evaluations of test.py play the mean action. The fixed-goal run (PPO_logs/<env>/PPO_<env>_log_<n>.csv) is
trained and logged on the D4RL goal; the goal-conditioned run (PPO_logs/<env>/random_goals/) on a new train goal
every episode.

The two kinds of steps are not comparable: the figure puts them on two separate panels, each with its own x axis.

    python script/eval_sample_efficiency.py --mazes umaze --episodes 100
    python script/eval_sample_efficiency.py --skip-diffuser          # PPO curves and figures only
"""
import os
import re
import sys
import csv
import glob
import argparse
import statistics
import subprocess

import torch

from eval_multiseed import ROOT, MAZES, DIFFUSER_HORIZONS, env_name, parse_per_maze, read_csv, mean_std

SCRIPT = os.path.join(ROOT, "script")

# run folders laid out as <logbase>/<env>/diffusion/H*_T*/state_N.pt: the GPU run of umaze trained into
# Diffuser_preTrained, the 2 M-step medium and large runs copied back from the cluster (cluster/README.md)
DEFAULT_LOGBASES = {"umaze": os.path.join(ROOT, "Diffuser_preTrained"),
                    "medium": os.path.join(ROOT, "cluster_runs", "medium_steps2000000_seed1"),
                    "large": os.path.join(ROOT, "cluster_runs", "large_steps2000000_seed1")}

CHECKPOINT = re.compile(r"state_(\d+)\.pt$")

# colors of the reference categorical palette, one per method (fixed, whatever the maze)
COLORS = {"diffuser": "#2a78d6", "ppo": "#eb6834", "ppo_goals": "#1baf7a"}


#################################### Diffuser ##################################
def checkpoint_dir(logbase, maze):
    return os.path.join(logbase, env_name(maze), "diffusion", DIFFUSER_HORIZONS[maze])


def checkpoint_labels(folder, every=None):
    # labels N of the state_N.pt of a folder, in increasing order; with `every`, only the multiples of it and the
    # last label (the end of training)
    labels = sorted(int(m.group(1)) for m in (CHECKPOINT.search(name) for name in os.listdir(folder)) if m)
    if every and labels:
        labels = sorted({label for label in labels if label % every == 0} | {labels[-1]})
    return labels


def evaluate_checkpoints(maze, logbase, labels, seeds, episodes, out_dir):
    """Evaluates each (checkpoint, seed) once into out_dir/state<label>_seed<seed>.csv; finished ones are skipped.

    Returns one row per checkpoint: label, actual step, seeds, episodes per seed, then success, reached and
    normalized score as mean and std across seeds.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for label in labels:
        checkpoint = os.path.join(checkpoint_dir(logbase, maze), "state_{}.pt".format(label))
        # actual training step: state_N.pt is rewritten every 1000 steps until the next label
        step = torch.load(checkpoint, map_location="cpu")["step"]
        stats = []
        for seed in seeds:
            out = os.path.join(out_dir, "state{}_seed{}.csv".format(label, seed))
            if os.path.exists(out):
                print("skipping {} state_{}.pt seed {} : {} exists".format(env_name(maze), label, seed, out))
            else:
                # temporary file renamed once complete: an interrupted run leaves no csv
                partial = out + ".partial"
                cmd = [sys.executable, os.path.join(SCRIPT, "test_diffuser.py"), "--env", env_name(maze),
                       "--logbase", logbase, "--epoch", str(label), "--episodes", str(episodes),
                       "--seed", str(seed), "--out", partial]
                print(">>> " + " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)
                os.replace(partial, out)
            episode_rows = read_csv(out)
            if len(episode_rows) != episodes:
                sys.exit("{} has {} episodes, not {}: delete it or choose another --out-root".format(
                    out, len(episode_rows), episodes))
            stats.append({key: statistics.mean(float(row[key]) for row in episode_rows)
                          for key in ("success", "reached", "score")})
        row = {"label": label, "step": step, "seeds": " ".join(str(seed) for seed in seeds),
               "episodes_per_seed": episodes}
        for key in ("success", "reached", "score"):
            row[key + "_mean"], row[key + "_std"] = mean_std([s[key] for s in stats])
        rows.append(row)
    return rows


##################################### PPO ######################################
def latest_log(pattern):
    # highest run number: the run that wrote the provided weights (a new training overwrites them)
    logs = glob.glob(pattern)
    if not logs:
        return None
    return max(logs, key=lambda path: int(re.search(r"_log_(\d+)\.csv$", path).group(1)))


def ppo_logs(maze):
    env = env_name(maze)
    return {"ppo": latest_log(os.path.join(ROOT, "PPO_logs", env, "PPO_{}_log_*.csv".format(env))),
            "ppo_goals": latest_log(os.path.join(ROOT, "PPO_logs", env, "random_goals",
                                                 "PPO_{}_goals_log_*.csv".format(env)))}


def ppo_curve(path, bin_steps):
    """Training success of a PPO log, averaged over bins of `bin_steps` environment steps.

    Each log row covers the same number of episodes (log_freq = 2 episodes of fixed length, see train.py),
    so the bin mean of the rows is the success rate over the episodes of the bin.
    """
    bins = {}
    for row in read_csv(path):
        index = (int(row["timestep"]) - 1) // bin_steps
        bins.setdefault(index, []).append(row)
    curve = []
    for index in sorted(bins):
        rows = bins[index]
        timesteps = [int(row["timestep"]) for row in rows]
        curve.append({"bin_start": index * bin_steps, "bin_end": (index + 1) * bin_steps,
                      "timestep_mean": statistics.mean(timesteps), "timestep_last": max(timesteps),
                      "log_rows": len(rows),
                      "success_rate": statistics.mean(float(row["success_rate"]) for row in rows),
                      # the oldest umaze log predates reached_rate
                      "reached_rate": (statistics.mean(float(row["reached_rate"]) for row in rows)
                                       if "reached_rate" in rows[0] else "")})
    return curve


def ppo_final_evaluation(maze, method):
    # success of the final weights in the committed greedy evaluations (mean across seeds), if they exist:
    # fixed-goal PPO on the D4RL goal, goal-conditioned PPO on the train goals
    env = env_name(maze)
    if method == "ppo":
        pattern = os.path.join(ROOT, "PPO_logs", env, "eval_PPO_1_0_seed*.csv")
    else:
        pattern = os.path.join(ROOT, "PPO_logs", env, "generalization", "eval_PPO_goals_1_0_train_seed*.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    return statistics.mean(statistics.mean(int(row["success"]) for row in read_csv(path)) for path in paths), len(paths)


#################################### Output ####################################
def write_csv(path, rows, header):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print("saved : " + path)


def plot(maze, diffuser_rows, ppo_curves, ppo_finals, bin_steps, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    millions = FuncFormatter(lambda x, _: "{:g} M".format(x / 1e6) if x else "0")

    if diffuser_rows:
        steps = [row["step"] for row in diffuser_rows]
        success = [100 * row["success_mean"] for row in diffuser_rows]
        std = [100 * row["success_std"] for row in diffuser_rows]
        seeds = diffuser_rows[0]["seeds"].split()
        left.plot(steps, success, color=COLORS["diffuser"], linewidth=2, marker="o", markersize=5)
        if len(seeds) > 1:
            left.fill_between(steps, [s - d for s, d in zip(success, std)], [s + d for s, d in zip(success, std)],
                              color=COLORS["diffuser"], alpha=0.15, linewidth=0)
        left.set_title("Diffuser: evaluation of each checkpoint\n({} episode(s) x seed(s) {}{})".format(
            diffuser_rows[0]["episodes_per_seed"], ", ".join(seeds),
            ", band = std across seeds" if len(seeds) > 1 else ""), fontsize=10)
    else:
        left.text(0.5, 0.5, "no Diffuser checkpoint evaluated", ha="center", va="center",
                  transform=left.transAxes, color="#52514e")
        left.set_title("Diffuser", fontsize=10)
        left.set_xticks([])
    left.set_xlabel("Diffuser training steps (gradient updates on the offline D4RL dataset,\n"
                    "no environment interaction)")
    left.set_ylabel("success rate (at the goal at the last step)")

    names = {"ppo": "fixed-goal PPO (D4RL goal)", "ppo_goals": "goal-conditioned PPO (random train goals)"}
    for method, curve in ppo_curves.items():
        right.plot([point["timestep_mean"] for point in curve], [100 * point["success_rate"] for point in curve],
                   color=COLORS[method], linewidth=2, label=names[method] + ": training episodes")
        final = ppo_finals.get(method)
        if final is not None:
            right.plot([curve[-1]["timestep_last"]], [100 * final[0]], linestyle="none", marker="D", markersize=8,
                       color=COLORS[method], markeredgecolor="white", markeredgewidth=1.5,
                       label=names[method] + ": final weights, greedy evaluation ({} seeds)".format(final[1]))
    if ppo_curves:
        right.set_title("PPO: success of the training episodes (exploration noise included),\n"
                        "mean over bins of {:,} environment steps".format(bin_steps), fontsize=10)
        right.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    right.set_xlabel("PPO environment steps (interactions with the maze)")

    for ax in (left, right):
        ax.set_xlim(left=0)
        ax.set_ylim(-3, 103)
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.xaxis.set_major_formatter(millions)
        ax.grid(True, color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#a3a29c")
        ax.spines["bottom"].set_color("#a3a29c")
    fig.suptitle("{}: success rate against training steps (the two x axes are different quantities)".format(
        env_name(maze)), fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved : " + out)


def main():
    parser = argparse.ArgumentParser(description="Success rate against training steps: evaluates every Diffuser "
                                                 "checkpoint of a run, reads PPO's training logs, one figure per maze")
    parser.add_argument("--mazes", nargs="+", choices=MAZES, default=list(MAZES))
    parser.add_argument("--logbase", nargs="+", default=[], metavar="MAZE=FOLDER",
                        help="Diffuser run folder per maze, laid out as FOLDER/<env>/diffusion/H*_T*/state_N.pt "
                             "(default: {}); never written to".format(
                                 " ".join("{}={}".format(m, os.path.relpath(f, ROOT))
                                          for m, f in DEFAULT_LOGBASES.items())))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--episodes", type=int, default=100, help="episodes per seed and checkpoint")
    parser.add_argument("--every", type=int, default=None, metavar="N",
                        help="only the labels that are multiples of N, plus the last one (default: every checkpoint)")
    parser.add_argument("--skip-diffuser", action="store_true", help="no Diffuser evaluation, PPO curves only")
    parser.add_argument("--ppo-bin", type=int, default=50000, help="PPO bin width, in environment steps")
    parser.add_argument("--out-root", default=ROOT,
                        help="folder that receives Diffuser_logs/<env>/, PPO_logs/<env>/ and figures/ (default: the repo)")
    args = parser.parse_args()

    logbases = parse_per_maze(parser, args.logbase, "--logbase", DEFAULT_LOGBASES, os.path.abspath)

    for maze in args.mazes:
        env = env_name(maze)
        print("============================================================================================")
        print(env)

        diffuser_rows = []
        folder = checkpoint_dir(logbases[maze], maze)
        if args.skip_diffuser:
            pass
        elif not os.path.isdir(folder):
            print("skipping Diffuser {} : no checkpoint folder {} (see --logbase)".format(env, folder))
        else:
            labels = checkpoint_labels(folder, args.every)
            print("Diffuser checkpoints in {} : {}".format(folder, " ".join(str(label) for label in labels)))
            out_dir = os.path.join(args.out_root, "Diffuser_logs", env, "sample_efficiency")
            diffuser_rows = evaluate_checkpoints(maze, logbases[maze], labels, args.seeds, args.episodes, out_dir)
            write_csv(os.path.join(args.out_root, "Diffuser_logs", env, "sample_efficiency.csv"), diffuser_rows,
                      ["label", "step", "seeds", "episodes_per_seed", "success_mean", "success_std",
                       "reached_mean", "reached_std", "score_mean", "score_std"])

        ppo_curves, ppo_finals, ppo_rows = {}, {}, []
        for method, path in ppo_logs(maze).items():
            if path is None:
                print("skipping {} {} : no training log".format(method, env))
                continue
            print("{} training log : {}".format(method, os.path.relpath(path, ROOT)))
            ppo_curves[method] = ppo_curve(path, args.ppo_bin)
            ppo_finals[method] = ppo_final_evaluation(maze, method)
            ppo_rows += [dict(method=method, log=os.path.relpath(path, ROOT), **point) for point in ppo_curves[method]]
        if ppo_rows:
            write_csv(os.path.join(args.out_root, "PPO_logs", env, "sample_efficiency.csv"), ppo_rows,
                      ["method", "log", "bin_start", "bin_end", "timestep_mean", "timestep_last", "log_rows",
                       "success_rate", "reached_rate"])

        plot(maze, diffuser_rows, ppo_curves, ppo_finals, args.ppo_bin,
             os.path.join(args.out_root, "figures", "{}_sample_efficiency.png".format(env)))

        for row in diffuser_rows:
            print("Diffuser state_{}.pt (step {}) : success {:.1f} ± {:.1f} %, reached {:.1f} %, score {:.1f}".format(
                row["label"], row["step"], 100 * row["success_mean"], 100 * row["success_std"],
                100 * row["reached_mean"], row["score_mean"]))
    print("============================================================================================")


if __name__ == '__main__':
    main()
