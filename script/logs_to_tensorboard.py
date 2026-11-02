import os
import re
import csv
import glob
import argparse
import statistics

from torch.utils.tensorboard import SummaryWriter

# repo root (parent of script/): logs are read from there, wherever the script is launched from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIFFUSER_LOGS = os.path.join(ROOT, "Diffuser_logs", "maze2d-umaze-v1")
PPO_LOGS = os.path.join(ROOT, "PPO_logs")

GPU_RUN = "diffuser_umaze_gpu_seed1"
CPU_RUN = "diffuser_umaze_cpu_seed1"

# the training that produced each evaluated checkpoint; the step in the file name is the true training step
# printed by test_diffuser.py, not the state_<label>.pt label. Step 0 comes from a separate 1-step run.
EVAL_RUNS = {0: CPU_RUN, 9000: CPU_RUN, 34000: CPU_RUN, 1999000: GPU_RUN}

PPO_RUNS = {"ppo_umaze_log_1": "maze2d-umaze-v1/PPO_maze2d-umaze-v1_log_1.csv",
            "ppo_umaze_log_0_old_params": "maze2d-umaze-v1/PPO_maze2d-umaze-v1_log_0.csv",
            "ppo_medium_log_0": "maze2d-medium-v1/PPO_maze2d-medium-v1_log_0.csv",
            "ppo_large_log_0": "maze2d-large-v1/PPO_maze2d-large-v1_log_0.csv"}

# the only lines kept from a Diffuser log; the warnings and config dumps around them never match
TRAIN_LINE = re.compile(r"(\d+):\s+(-?[\d.]+) \| a0_loss:\s+(-?[\d.]+) \| t:\s+(-?[\d.]+)")
EVAL_30EP_LINE = re.compile(r"EVAL label=\d+ episodes : (\d+) \(training step (\d+), seed 1\) "
                            r"average normalized score : (-?[\d.]+) success rate \(at goal at end\) : ([\d.]+) "
                            r"reached goal rate : ([\d.]+)")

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


def add_eval(writer, prefix, step, success, reached, score):
    add_scalars(writer, prefix + "/success_rate", [(step, success)])
    add_scalars(writer, prefix + "/reached_rate", [(step, reached)])
    add_scalars(writer, prefix + "/normalized_score_mean", [(step, score)])


def convert_diffuser(out_dir):
    writers = {}
    for run, log in ((GPU_RUN, "train_gpu.log"), (CPU_RUN, "train_seed1.log")):
        rows = parse_train_log(os.path.join(DIFFUSER_LOGS, log))
        kept, stalls = split_timing(rows)
        writers[run] = writer = open_run(out_dir, run)

        add_scalars(writer, "train/logged_loss_last_batch_div_by_2", [(row[0], row[1]) for row in rows])
        add_scalars(writer, "train/a0_loss_last_batch", [(row[0], row[2]) for row in rows])
        add_scalars(writer, "timing/seconds_per_100_steps_excl_stalls_and_epoch_starts", kept)

        print("{} : {} log lines, steps {} to {}".format(run, len(rows), rows[0][0], rows[-1][0]))
        print("  training time excluding stalls : {:.1f} h".format(sum(t for _, t in kept) / 3600))
        for step, t in stalls:
            print("  stall left out of the timing curve : {:.0f} s at step {}".format(t, step))

    # 100-episode evaluations: per-episode CSV files
    evals = {int(re.search(r"eval_step(\d+)_seed1", path)[1]): path
             for path in glob.glob(os.path.join(DIFFUSER_LOGS, "eval_step*_seed1.csv"))}
    for step, path in sorted(evals.items()):    # TensorBoard drops points written out of step order
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        scores = [float(row["score"]) for row in rows]
        prefix = "eval_{}ep".format(len(rows))
        writer = writers[EVAL_RUNS[step]]
        add_eval(writer, prefix, step,
                 sum(int(row["success"]) for row in rows) / len(rows),
                 sum(int(row["reached"]) for row in rows) / len(rows),
                 statistics.mean(scores))
        add_scalars(writer, prefix + "/normalized_score_stderr",
                    [(step, statistics.stdev(scores) / len(scores) ** 0.5)])
        print("{} : {} episodes at training step {}".format(EVAL_RUNS[step], len(rows), step))

    # 30-episode evaluations: only the rounded averages exist, all from the CPU training
    with open(os.path.join(DIFFUSER_LOGS, "eval_30ep_summary.log")) as f:
        for match in filter(None, (EVAL_30EP_LINE.fullmatch(line.strip()) for line in f)):
            episodes, step = int(match[1]), int(match[2])
            add_eval(writers[CPU_RUN], "eval_{}ep".format(episodes), step,
                     float(match[4]), float(match[5]), float(match[3]))
            print("{} : {} episodes at training step {}".format(CPU_RUN, episodes, step))

    for writer in writers.values():
        writer.close()


def convert_ppo(out_dir):
    for run, log in PPO_RUNS.items():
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
