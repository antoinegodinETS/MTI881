#!/usr/bin/env bash
# Installe l'environnement conda "mti881" pour D4RL Maze2D dans WSL (Ubuntu).
# Usage (depuis la racine du dépôt, dans un terminal Ubuntu) : bash setup_wsl.sh
# Sur une machine avec GPU NVIDIA : bash setup_wsl.sh environment-gpu.yml (environnement "mti881-gpu")
set -euo pipefail

ENV_FILE="${1:-environment.yml}"
ENV_NAME="$(sed -n 's/^name: *//p' "$ENV_FILE")"

# 1. Paquets système nécessaires pour compiler mujoco-py (demande le mot de passe sudo)
sudo apt-get update
sudo apt-get install -y build-essential libosmesa6-dev libgl1-mesa-dev libglew-dev libglfw3 patchelf

# 2. MuJoCo 2.1.0 (binaire utilisé par mujoco-py) dans ~/.mujoco/mujoco210
if [ ! -d "$HOME/.mujoco/mujoco210" ]; then
    mkdir -p "$HOME/.mujoco"
    wget -q https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz -O /tmp/mujoco210.tar.gz
    tar -xzf /tmp/mujoco210.tar.gz -C "$HOME/.mujoco"
    rm /tmp/mujoco210.tar.gz
fi

# 3. Environnement conda
eval "$(conda shell.bash hook)"
if conda env list | grep -q "^$ENV_NAME "; then
    conda env update -n "$ENV_NAME" -f "$ENV_FILE" --prune
else
    conda env create -f "$ENV_FILE"
fi

# 4. mujoco-py a besoin de trouver MuJoCo au moment de l'import ; on masque aussi
#    l'avertissement de D4RL sur CARLA (simulateur non utilisé ici)
#    LD_PRELOAD de GLEW : sinon la fenêtre de rendu échoue ("GLEW initalization error: Missing GL version")
conda env config vars set -n "$ENV_NAME" LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin" D4RL_SUPPRESS_IMPORT_ERROR=1 \
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so

# 5. Vérification (la première importation de mujoco_py compile son extension, ~1 min)
conda activate "$ENV_NAME"
python -c "import gym, d4rl; env = gym.make('maze2d-umaze-v1'); print('OK', env.reset().shape, env.action_space)"
