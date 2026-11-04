import os
import re
import csv
import glob
import argparse
import statistics

from torch.utils.tensorboard import SummaryWriter

# repo root (parent of script/): logs are read from there, wherever the script is launched from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIFFUSER_LOGS = os.path.join(ROOT, "Diffuser_logs")
PPO_LOGS = os.path.join(ROOT, "PPO_logs")

# one TensorBoard run per GPU training, named diffuser_<maze>_gpu_seed1; its evaluations are found from the
# eval_step<step>_seed<seed>.csv file names, where step is the true training step printed by test_diffuser.py
# (not the state_<label>.pt label). The CPU training of umaze is left out of TensorBoard on purpose.
MAZES = ("umaze", "medium", "large")

# evaluations of the CPU training, kept in Diffuser_logs/ but not shown next to the GPU curves
CPU_EVAL_STEPS = {"umaze": {9000, 34000}}
# step 0 is not a checkpoint of the GPU training: it comes from a separate 1-step run, i.e. untrained weights
UNTRAINED_NOTE = ("Step 0 of the eval_* curves is an untrained model (weights from a separate 1-step run), "
                  "not a checkpoint of this training.")
EVAL_FILE = re.compile(r"eval_step(\d+)_seed(\d+)\.csv")

PPO_RUNS = {"ppo_umaze_log_1": "maze2d-umaze-v1/PPO_maze2d-umaze-v1_log_1.csv",
            "ppo_umaze_log_0_old_params": "maze2d-umaze-v1/PPO_maze2d-umaze-v1_log_0.csv",
            "ppo_medium_log_0": "maze2d-medium-v1/PPO_maze2d-medium-v1_log_0.csv",
            "ppo_large_log_0": "maze2d-large-v1/PPO_maze2d-large-v1_log_0.csv"}
# goal-conditioned PPO (train.py --random_goals): every log found, one run ppo_goals_<maze>_log_<n> each
GOALS_LOG = re.compile(r"maze2d-(\w+)-v1/random_goals/PPO_maze2d-\1-v1_goals_log_(\d+)\.csv")

# the only lines kept from a Diffuser log; the warnings and config dumps around them never match
TRAIN_LINE = re.compile(r"(\d+):\s+(-?[\d.]+) \| a0_loss:\s+(-?[\d.]+) \| t:\s+(-?[\d.]+)")

STALL_FACTOR = 10           # a 100-step interval this many times longer than the median is a stall, not throughput
STEPS_PER_EPOCH = 10000     # n_steps_per_epoch: upstream restarts its timer at each multiple of this


def parse_train_log(path):
    # returns [(step, loss, a0_loss, t)] in log order
    with open(path, errors="replace") as f:
        matches = [TRAIN_LINE.fullmatch(line.strip()) for line in f]
    rows = [(int(m[1]), float(m[2]), float(m[3]), float(m[4])) for m in matches if m]
    steps = [row[0] for row in rows]
    if steps != sorted(set(steps)):
        raise ValueError("steps are not strictly increasing in " + path)
    return rows


def split_timing(rows):
    # t is the duration of the last 100 steps, except on the first line of each epoch: upstream has just
    # restarted its timer, so t covers about one step (and even reads -0.82 s at step 1,470,000)
    timed = [(step, t) for step, _, _, t in rows if step % STEPS_PER_EPOCH != 0]
    limit = STALL_FACTOR * statistics.median(t for _, t in timed)
    kept = [(step, t) for step, t in timed if t <= limit]
    stalls = [(step, t) for step, t in timed if t > limit]
    return kept, stalls


def open_run(out_dir, run):
    # reconverting must not stack a second copy of the curves on top of the first
    run_dir = os.path.join(out_dir, run)
    for old in glob.glob(os.path.join(run_dir, "events.out.tfevents.*")):
        os.remove(old)
    return SummaryWriter(run_dir)


def add_scalars(writer, tag, points):
    # wall time is fixed: the logs have no timestamps, so only the STEP axis of TensorBoard is meaningful
    for step, value in points:
        writer.add_scalar(tag, value, step, walltime=0)


def add_csv_eval(writer, prefix, step, path):
    # 100-episode evaluation: per-episode CSV file written by test_diffuser.py
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    scores = [float(row["score"]) for row in rows]
    prefix = prefix.format(episodes=len(rows))
    add_scalars(writer, prefix + "/success_rate", [(step, sum(int(row["success"]) for row in rows) / len(rows))])
    add_scalars(writer, prefix + "/reached_rate", [(step, sum(int(row["reached"]) for row in rows) / len(rows))])
    add_scalars(writer, prefix + "/normalized_score_mean", [(step, statistics.mean(scores))])
    add_scalars(writer, prefix + "/normalized_score_stderr", [(step, statistics.stdev(scores) / len(scores) ** 0.5)])
    return len(rows)


def convert_diffuser(out_dir):
    for maze in MAZES:
        maze_logs = os.path.join(DIFFUSER_LOGS, "maze2d-{}-v1".format(maze))
        log = os.path.join(maze_logs, "train_gpu.log")
        if not os.path.exists(log):
            continue
        run = "diffuser_{}_gpu_seed1".format(maze)
        rows = parse_train_log(log)
        kept, stalls = split_timing(rows)
        writer = open_run(out_dir, run)

        add_scalars(writer, "train/logged_loss_last_batch_div_by_2", [(row[0], row[1]) for row in rows])
        add_scalars(writer, "train/a0_loss_last_batch", [(row[0], row[2]) for row in rows])
        add_scalars(writer, "timing/seconds_per_100_steps_excl_stalls_and_epoch_starts", kept)

        print("{} : {} log lines, steps {} to {}".format(run, len(rows), rows[0][0], rows[-1][0]))
        print("  median throughput : {:.1f} steps/s".format(100 / statistics.median(t for _, t in kept)))
        print("  training time excluding stalls : {:.1f} h".format(sum(t for _, t in kept) / 3600))
        for step, t in stalls:
            print("  stall left out of the timing curve : {:.0f} s at step {}".format(t, step))

        evals = {}
        for name in os.listdir(maze_logs):
            match = EVAL_FILE.fullmatch(name)
            if match and int(match[1]) not in CPU_EVAL_STEPS.get(maze, ()):
                evals[int(match[1]), int(match[2])] = os.path.join(maze_logs, name)
        for (step, seed), path in sorted(evals.items()):    # TensorBoard drops points written out of step order
            prefix = "eval_{episodes}ep" + ("" if seed == 1 else "_seed{}".format(seed))
            episodes = add_csv_eval(writer, prefix, step, path)
            print("  {} episodes at training step {}, seed {}{}".format(
                episodes, step, seed, " (untrained)" if step == 0 else ""))
        if any(step == 0 for step, _ in evals):
            writer.add_text("notes", UNTRAINED_NOTE, 0, walltime=0)
        writer.close()


def goals_runs():
    runs = {}
    for path in sorted(glob.glob(os.path.join(PPO_LOGS, "maze2d-*-v1", "random_goals", "PPO_*_goals_log_*.csv"))):
        match = GOALS_LOG.fullmatch(os.path.relpath(path, PPO_LOGS).replace(os.sep, "/"))
        if match:
            runs["ppo_goals_{}_log_{}".format(match[1], match[2])] = os.path.relpath(path, PPO_LOGS)
    return runs


def convert_ppo(out_dir):
    for run, log in {**PPO_RUNS, **goals_runs()}.items():
        with open(os.path.join(PPO_LOGS, log), newline="") as f:
            rows = list(csv.DictReader(f))
        writer = open_run(out_dir, run)
        # one row averages the few episodes finished since the last row, exploration noise included
        for column, tag in (("reward", "train_ppo/episode_reward_window_avg"),
                            ("success_rate", "train_ppo/success_rate_window_avg"),
                            ("reached_rate", "train_ppo/reached_rate_window_avg")):
            if column in rows[0]:   # the first umaze log has no reached_rate
                add_scalars(writer, tag, [(int(row["timestep"]), float(row[column])) for row in rows])
        writer.close()
        print("{} : {} log lines, steps {} to {}".format(run, len(rows), rows[0]["timestep"], rows[-1]["timestep"]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert the PPO and Diffuser training logs to TensorBoard event files")
    parser.add_argument("--out", default=os.path.join(ROOT, "tensorboard_logs"), help="folder of the event files, one subfolder per training")
    args = parser.parse_args()

    convert_diffuser(args.out)
    convert_ppo(args.out)
    print("event files saved in : " + args.out)
