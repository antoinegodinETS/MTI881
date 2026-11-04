#!/bin/bash
# Diffuser training speed on one GPU size: 3000 steps per maze, prints steps/s and the chunk count
# for a 2,000,000-step run in 24 h chunks. About 15 min. Submit from the repository root, once per size
# (Rorqual's Slurm names: the short h100_1g.10gb form is rejected there):
#   for g in nvidia_h100_80gb_hbm3_1g.10gb nvidia_h100_80gb_hbm3_2g.20gb nvidia_h100_80gb_hbm3_3g.40gb h100; do
#       sbatch --gpus=$g:1 cluster/bench_diffuser.sh; done
#SBATCH --job-name=bench-diffuser
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=15G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out

REPO=${MTI881_REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/cluster/env.sh" || exit 1
mti881_stage_datasets || exit 1
nvidia-smi -L

STEPS=2000000          # run length used for the chunk estimate
CHUNK_HOURS=23.5       # usable hours of a 24 h chunk (stop signal 10 min before the end, start-up)
for MAZE in umaze medium large; do
    mti881_maze $MAZE
    LOG=$SLURM_TMPDIR/bench_$MAZE.log
    python -u "$REPO/script/train_diffuser.py" --env $MTI881_ENV --steps 3000 --saves 1 \
        --logbase "$SLURM_TMPDIR/bench" $MTI881_MAZE_ARGS > "$LOG" 2>&1 || { tail -n 30 "$LOG"; continue; }
    grep -E '^device|^gpu memory' "$LOG"
    # each progress line ends with "t: <seconds for the last 100 steps>"; the first two include start-up
    grep -E '^[0-9]+: ' "$LOG" | tail -n +3 | awk -v maze=$MAZE -v steps=$STEPS -v chunk=$CHUNK_HOURS '
        { t += $NF; n++ }
        END { rate = 100 * n / t; hours = steps / rate / 3600; c = hours * 1.1 / chunk;   # +10% margin
              n_chunks = (c == int(c)) ? c : int(c) + 1;
              printf "%s: %.1f steps/s -> %d steps in %.1f h -> --array=1-%d%%1 --time=24:00:00\n",
                     maze, rate, steps, hours, n_chunks }'
done
