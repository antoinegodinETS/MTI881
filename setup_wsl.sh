#!/usr/bin/env bash
# Installs the "mti881" conda environment for D4RL Maze2D in WSL (Ubuntu).
# Usage (from the repository root, in an Ubuntu terminal): bash setup_wsl.sh
# On a machine with an NVIDIA GPU: bash setup_wsl.sh environment-gpu.yml ("mti881-gpu" environment)
set -euo pipefail

ENV_FILE="${1:-environment.yml}"
ENV_NAME="$(sed -n 's/^name: *//p' "$ENV_FILE")"

# 1. System packages needed to build mujoco-py (asks for the sudo password)
sudo apt-get update
sudo apt-get install -y build-essential libosmesa6-dev libgl1-mesa-dev libglew-dev libglfw3 patchelf

# 2. MuJoCo 2.1.0 (binaries used by mujoco-py) in ~/.mujoco/mujoco210
if [ ! -d "$HOME/.mujoco/mujoco210" ]; then
    mkdir -p "$HOME/.mujoco"
    wget -q https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz -O /tmp/mujoco210.tar.gz
    tar -xzf /tmp/mujoco210.tar.gz -C "$HOME/.mujoco"
    rm /tmp/mujoco210.tar.gz
fi

# 3. Conda environment
eval "$(conda shell.bash hook)"
if conda env list | grep -q "^$ENV_NAME "; then
    conda env update -n "$ENV_NAME" -f "$ENV_FILE" --prune
else
    conda env create -f "$ENV_FILE"
fi

# 4. mujoco-py must find MuJoCo at import time; D4RL's warning about CARLA (a simulator
#    not used here) is also hidden
#    LD_PRELOAD of GLEW: otherwise the render window fails ("GLEW initalization error: Missing GL version")
conda env config vars set -n "$ENV_NAME" LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin" D4RL_SUPPRESS_IMPORT_ERROR=1 \
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so

# 5. Check (the first import of mujoco_py builds its extension, ~1 min)
conda activate "$ENV_NAME"
python -c "import gym, d4rl; env = gym.make('maze2d-umaze-v1'); print('OK', env.reset().shape, env.action_space)"
