#!/bin/bash
# Diffuser training on one maze and seed, as a chain of resumable chunks (one array task at a time).
# Submit from the repository root, with N and --time from the benchmark (cluster/README.md):
#   sbatch --array=1-N%1 --time=24:00:00 cluster/train_diffuser.sh <umaze|medium|large> [seed=1] [steps=2000000]
# Every chunk continues the same run folder on scratch ($MTI881_SCRATCH/diffuser/<maze>_steps<steps>_seed<seed>)
# from its latest checkpoint, and copies it to $MTI881_PROJECT/results/diffuser/ when it stops.
# Once the run is complete, the chunk that finishes it cancels the remaining pending chunks.
#SBATCH --job-name=diffuser
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1   # MIG 1/8 of an H100, 10 GB (peak use ~1.2 GB); change after the benchmark
#SBATCH --cpus-per-task=2              # main process + 1 DataLoader worker
#SBATCH --mem=15G
#SBATCH --time=24:00:00                # per chunk; override at submission
#SBATCH --array=1-1%1                  # override at submission: --array=1-N%1
#SBATCH --signal=B:USR1@600            # 10 min before the time limit: stop training and copy the run
#SBATCH --output=%x-%A_%a.out

MAZE=$1; SEED=${2:-1}; STEPS=${3:-2000000}
SAVES=100                              # one checkpoint label every STEPS/100 steps (20,000 for 2M), as the umaze 2M run

REPO=${MTI881_REPO:-$SLURM_SUBMIT_DIR}
source "$REPO/cluster/env.sh" || exit 1
mti881_maze "$MAZE" || exit 1
RUN=$MTI881_SCRATCH/diffuser/${MAZE}_steps${STEPS}_seed${SEED}
DEST=$MTI881_PROJECT/results/diffuser
mkdir -p "$RUN" "$DEST" || exit 1
echo "chunk ${SLURM_ARRAY_TASK_ID:-1} of array ${SLURM_ARRAY_JOB_ID:-none} (job $SLURM_JOB_ID) on $(hostname): $MTI881_ENV seed $SEED, $STEPS steps -> $RUN"
echo "$(date -Is) job $SLURM_JOB_ID chunk ${SLURM_ARRAY_TASK_ID:-1} commit $(git -C "$REPO" rev-parse HEAD)" >> "$RUN/chunks.txt"

mti881_stage_datasets || exit 1   # compute nodes have no internet: D4RL must find the files
nvidia-smi -L

# training in the background, so the stop signal is handled while it runs; its log continues across chunks
python -u "$REPO/script/train_diffuser.py" --env "$MTI881_ENV" --seed "$SEED" --steps "$STEPS" --saves "$SAVES" \
    --logbase "$RUN" --resume $MTI881_MAZE_ARGS >> "$RUN/train.log" 2>&1 &
PY=$!
STOPPED=0
trap 'STOPPED=1; echo "$(date -Is) time limit near: stopping training"; kill -TERM $PY' USR1
wait $PY; STATUS=$?
while kill -0 $PY 2>/dev/null; do wait $PY; STATUS=$?; done   # wait was interrupted by the signal
echo "$(date -Is) training exited with status $STATUS (stopped by time limit: $STOPPED)"
grep -E '^[0-9]+: ' "$RUN/train.log" | tail -n 1

# keep a backed-up copy (scratch is purged after 60 days); --no-g --no-p: /project quotas are per group
rsync -a --no-g --no-p "$RUN" "$DEST/" && echo "copied to $DEST/$(basename "$RUN")"

if [ $STOPPED = 0 ] && [ $STATUS = 0 ]; then
    echo "run complete"
    [ -n "$SLURM_ARRAY_JOB_ID" ] && scancel --state=PENDING "$SLURM_ARRAY_JOB_ID"   # no more chunks needed
    exit 0
fi
[ $STOPPED = 1 ] && exit 0     # the next chunk resumes from the latest checkpoint
exit $STATUS                    # training failed: see $RUN/train.log (the next chunk will try again)
