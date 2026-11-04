#!/bin/bash
# One-time setup on a cluster LOGIN node (it has internet; compute nodes may not), about 20-30 min.
#   1. check MTI881_ACCOUNT in cluster/env.sh (def-chdesa)
#   2. copy the D4RL datasets from the PC (the script prints the command if they are missing)
#   3. bash ~/MTI881/cluster/setup.sh
# Safe to run again: finished steps are skipped. It stops at the first problem, with what to do.
# Plan A of the cluster report (section 4.4): Python 3.10 virtualenv, Alliance wheels, MuJoCo 2.1.0.

die() { echo; echo "SETUP STOPPED: $*" >&2; exit 1; }
step() { echo; echo "=== $* ==="; }

[ -n "$SLURM_JOB_ID" ] && die "run this on a login node, not in a job (it needs internet)"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -n "$MTI881_ACCOUNT" ] || die "set MTI881_ACCOUNT in $MTI881_REPO/cluster/env.sh first"
# build with the module's python, never from inside a virtualenv (one may be active in the calling shell)
if [ -n "$VIRTUAL_ENV" ]; then
    PATH=$(echo "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd:); export PATH
    unset VIRTUAL_ENV
fi
hash -r

step "1. Modules: StdEnv/2023 $MTI881_PYTHON_MODULE"
python3 --version 2>&1 | grep -q "Python 3.1[01]\." ||
    die "module $MTI881_PYTHON_MODULE did not load (module spider python); set MTI881_PYTHON_MODULE in env.sh"
python3 --version

step "2. MuJoCo 2.1.0 binaries for mujoco-py in ~/.mujoco/mujoco210"
if [ ! -f "$MUJOCO_PY_MUJOCO_PATH/bin/libmujoco210.so" ]; then
    mkdir -p ~/.mujoco &&
    wget -q https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz -O ~/mujoco210.tgz &&
    tar -xzf ~/mujoco210.tgz -C ~/.mujoco && rm ~/mujoco210.tgz || die "MuJoCo 2.1.0 download failed"
    setrpaths.sh --path "$MUJOCO_PY_MUJOCO_PATH" --add_origin || die "setrpaths.sh failed on $MUJOCO_PY_MUJOCO_PATH"
fi
ls "$MUJOCO_PY_MUJOCO_PATH/bin/libmujoco210.so"

step "3. OSMesa (mujoco-py's CPU build links -lOSMesa)"
# on Rorqual: /cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/{include/GL/osmesa.h,lib64/libOSMesa.so}
OSMESA_H=$(find "$EBROOTGENTOO" -maxdepth 4 -path '*include/GL/osmesa.h' 2>/dev/null | head -n 1)
OSMESA_LIB=$(find "$EBROOTGENTOO" -maxdepth 4 -name 'libOSMesa.so*' 2>/dev/null | head -n 1)
echo "header: ${OSMESA_H:-missing}   library: ${OSMESA_LIB:-missing}"
if [ -z "$OSMESA_H" ] || [ -z "$OSMESA_LIB" ]; then
    module spider mesa 2>&1 | head -n 20
    die "OSMesa not found in \$EBROOTGENTOO. Stop here: mujoco-py cannot be built natively.
  Either ask support@tech.alliancecan.ca to add OSMesa (GL/osmesa.h and libOSMesa) to the software stack,
  or switch to Plan B of the cluster report (section 4.5: Apptainer image of the conda environment).
  If 'module spider mesa' lists a module, try loading it, add it to env.sh, and run this script again."
fi

step "4. Project space: $MTI881_PROJECT"
mkdir -p "$MTI881_PROJECT/d4rl_datasets" "$MTI881_PROJECT/wheels" "$MTI881_PROJECT/results" "$MTI881_SCRATCH" ||
    die "cannot create $MTI881_PROJECT (check MTI881_ACCOUNT and the paths in env.sh: ls -l ~/links/projects)"
for f in maze2d-umaze-sparse-v1 maze2d-medium-sparse-v1 maze2d-large-sparse-v1; do
    [ -f "$MTI881_PROJECT/d4rl_datasets/$f.hdf5" ] ||
        die "dataset $f.hdf5 missing. From the PC (WSL), copy the three datasets (243 MB):
  rsync -avh --no-g --no-p ~/.d4rl/datasets/ $MTI881_USER@rorqual.alliancecan.ca:${MTI881_PROJECT#$HOME/}/d4rl_datasets/
  then run this script again"
done
ls -l "$MTI881_PROJECT/d4rl_datasets"

step "5. Wheels missing from the Alliance wheelhouse -> $MTI881_PROJECT/wheels"
have_wheel() { ls "$MTI881_PROJECT/wheels" 2>/dev/null | grep -qi "^$1-.*\.whl$"; }   # pip writes d4rl-..., any case
if ! have_wheel d4rl || ! have_wheel mjrl; then
    rm -rf "$HOME/tmp-wheelbuild"
    virtualenv --no-download "$HOME/tmp-wheelbuild" && source "$HOME/tmp-wheelbuild/bin/activate" &&
    pip install --no-index --upgrade pip &&
    pip wheel --no-deps -w "$MTI881_PROJECT/wheels" \
        gym==0.23.1 mujoco-py==2.1.2.14 typed-argument-parser==1.11.0 scikit-video==1.1.11 \
        "git+https://github.com/Farama-Foundation/D4RL@89141a689b0353b0dac3da5cba60da4b1b16254d" \
        "git+https://github.com/aravindr93/mjrl@3871d93763d3b49c4741e6daeaebbc605fe140dc" ||
        die "wheel build failed (see the pip error above)"
    deactivate; rm -rf "$HOME/tmp-wheelbuild"
fi
ls "$MTI881_PROJECT/wheels"

step "6. Project virtualenv: $MTI881_VENV"
# env.sh activates the virtualenv only once step 7 has passed and written this marker
rm -f "$MTI881_VENV/.mti881-setup-ok"
if [ -e "$MTI881_VENV" ] && ! "$MTI881_VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    [ -f "$MTI881_VENV/pyvenv.cfg" ] ||
        die "$MTI881_VENV exists but is not a virtualenv; move it away or set MTI881_VENV in env.sh"
    echo "unfinished virtualenv (no working pip): rebuilding $MTI881_VENV"
    rm -rf "$MTI881_VENV"
fi
if [ ! -e "$MTI881_VENV" ]; then
    virtualenv --no-download "$MTI881_VENV" || die "virtualenv failed"
fi
source "$MTI881_VENV/bin/activate"
# a previous run that stopped during this install is simply completed
pip install --no-index --upgrade pip &&
pip install --no-index --find-links "$MTI881_PROJECT/wheels" \
    "torch==2.6.*" "numpy==1.22.4" "cython<3" h5py matplotlib pandas scipy einops gitpython \
    tensorboard termcolor click tqdm imageio cffi "fasteners~=0.15" glfw \
    gym==0.23.1 mujoco-py==2.1.2.14 typed-argument-parser scikit-video ||
    die "pip install failed. For 'No matching distribution found for X': avail_wheels X;
  if X is absent, add it with: pip wheel --no-deps -w $MTI881_PROJECT/wheels X   then run this script again"
# --no-deps: D4RL's dm_control / pybullet / mujoco 3.x are not needed for maze2d
pip install --no-index --no-deps --find-links "$MTI881_PROJECT/wheels" d4rl mjrl || die "d4rl/mjrl install failed"
pip freeze --local > "$MTI881_PROJECT/requirements-alliance.txt"

step "7. Import check (compiles mujoco-py once, about 1 min)"
unset D4RL_SUPPRESS_IMPORT_ERROR   # a missing D4RL dependency must show, not hide maze2d
python -c "
import torch, mujoco_py, gym, d4rl
e = gym.make('maze2d-umaze-v1')
print('OK', 'python', __import__('sys').version.split()[0], 'torch', torch.__version__, 'obs', e.reset().shape,
      'dataset', len(e.get_dataset()['observations']))
" || die "import check failed. 'Unregistered env maze2d-umaze-v1' means a D4RL dependency is missing (see the
  error printed above it); an mujoco-py build or OSError [Errno 38] lock error: see the cluster report sections 4.3 and 10."
python -c "
import sys; sys.path.insert(0, '$MTI881_REPO/third_party/diffuser')
import diffuser.utils, diffuser.models, diffuser.datasets; print('OK diffuser imports')
" || die "Diffuser import failed"
touch "$MTI881_VENV/.mti881-setup-ok"

echo
echo "Setup done. Next: the GPU check and the benchmark (cluster/README.md, steps 3 and 4)."
