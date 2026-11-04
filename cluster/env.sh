# Environment of the MTI881 cluster jobs (Digital Research Alliance of Canada, Rorqual first).
# Sourced on the login node before setup and sbatch, and again by every job:
#   source ~/MTI881/cluster/env.sh
# Python 3.10 virtualenv (Plan A of the cluster report), MuJoCo 2.1.0 for mujoco-py, no conda.

# ===================== set once: your allocation account and user =====================
MTI881_ACCOUNT=def-chdesa     # the course professor's default allocation (CCDB, "My account")
MTI881_USER=${USER}            # cluster user name, e.g. godinets (the paths below use it)
# =======================================================================================

# Paths below are Rorqual's (~/links/...); on Nibi or Fir check `ls -l ~ ~/links` and `diskusage_report`.
MTI881_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                   # this clone, in $HOME
export MTI881_PROJECT=$HOME/links/projects/$MTI881_ACCOUNT/$MTI881_USER/mti881  # backed up: datasets, wheels, results
export MTI881_SCRATCH=$HOME/links/scratch/mti881                                # running trainings (purged after 60 days)
export MTI881_VENV=$HOME/venvs/mti881
export MTI881_PYTHON_MODULE=python/3.10   # python/3.10.13 on Rorqual

# every sbatch / salloc / srun of this shell charges this account (no --account needed)
export MTI881_REPO MTI881_ACCOUNT MTI881_USER
export SBATCH_ACCOUNT=$MTI881_ACCOUNT SALLOC_ACCOUNT=$MTI881_ACCOUNT SLURM_ACCOUNT=$MTI881_ACCOUNT

# modules: jobs inherit the submitting shell, so always start clean
module purge
module load StdEnv/2023 "$MTI881_PYTHON_MODULE"
if [ -f "$MTI881_VENV/.mti881-setup-ok" ]; then   # written by setup.sh once its import check passes
    source "$MTI881_VENV/bin/activate"
else
    echo "env.sh: virtualenv $MTI881_VENV missing or unfinished: run cluster/setup.sh (not activated)" >&2
fi

# mujoco-py 2.1: MuJoCo 2.1.0 binaries, CPU (OSMesa) build everywhere; MIG slices have no OpenGL/EGL
export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MUJOCO_PY_FORCE_CPU=1

# D4RL: datasets copied from the PC (compute nodes have no internet); jobs point this at $SLURM_TMPDIR
export D4RL_DATASET_DIR=$MTI881_PROJECT/d4rl_datasets
export D4RL_SUPPRESS_IMPORT_ERROR=1   # setup.sh unsets it for the import check

# one thread per requested core
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# Training arguments per maze: the repository defaults (README "Medium and large: dataset memory")
# usage: mti881_maze <umaze|medium|large>  -> sets MTI881_ENV and MTI881_MAZE_ARGS
mti881_maze() {
    case $1 in
        umaze)  MTI881_ENV=maze2d-umaze-v1;  MTI881_MAZE_ARGS="" ;;
        medium) MTI881_ENV=maze2d-medium-v1; MTI881_MAZE_ARGS="--max_path_length 13056" ;;
        large)  MTI881_ENV=maze2d-large-v1;  MTI881_MAZE_ARGS="--max_path_length 30496 --max_n_episodes 1100" ;;
        *) echo "unknown maze '$1' (umaze, medium or large)" >&2; return 1 ;;
    esac
}

# copy the D4RL datasets to the node-local disk of the job
mti881_stage_datasets() {
    mkdir -p "$SLURM_TMPDIR/d4rl" && cp "$MTI881_PROJECT"/d4rl_datasets/*.hdf5 "$SLURM_TMPDIR/d4rl/" &&
        export D4RL_DATASET_DIR=$SLURM_TMPDIR/d4rl
}
