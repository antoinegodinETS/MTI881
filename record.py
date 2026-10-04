# Enregistre quelques épisodes du modèle PPO entraîné en GIF (rendu MuJoCo hors écran,
# fonctionne dans WSL sans affichage). Usage : python record.py [sortie.gif] [nb_episodes] [seed]
import os, sys

# LD_PRELOAD de GLEW (requis pour la fenêtre de test.py) fait échouer le rendu hors écran :
# on relance ce script sans cette variable
if "libGLEW" in os.environ.get("LD_PRELOAD", ""):
    env_vars = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
    os.execve(sys.executable, [sys.executable] + sys.argv, env_vars)

import numpy as np, gym, d4rl, imageio
REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from ppo import PPO
from train import flatten_obs

args = sys.argv[1:] + [None] * 3
out = args[0] or "agent_maze2d.gif"
n_eps = int(args[1] or 4)
seed = int(args[2] or 1)
env = gym.make("maze2d-umaze-v1")
agent = PPO(6, 2, 3e-4, 1e-3, 0.995, 10, 0.2, True, 0.1)
agent.load(f"{REPO}/PPO_preTrained/maze2d-umaze-v1/PPO_maze2d-umaze-v1_1_0.pth")
env.reset(seed=seed); np.random.seed(seed)
import torch; torch.manual_seed(seed)

def cam(v):
    v.cam.lookat[:] = [2.75, 2.75, 0]; v.cam.distance = 7.0; v.cam.elevation = -90; v.cam.azimuth = 90

frames = []
for ep in range(n_eps):
    obs = env.reset(); state = flatten_obs(obs, env); total = 0
    env.step(np.zeros(2))  # place le marqueur du but (mis à jour seulement dans step)
    for t in range(300):
        a = np.clip(agent.select_greedy_action(state), -1, 1)
        obs, r, done, _ = env.step(a); state = flatten_obs(obs, env); total += r
        if t % 3 == 0:
            img = env.render(mode="rgb_array", width=320, height=320)
            cam(env.unwrapped.viewer)
            frames.append(img)
        if done: break
    print(f"episode {ep+1}: reward {total:.0f}, at goal at end {r > 0}")
imageio.mimsave(out, frames[1:], duration=0.05, loop=0)
print("saved", out, len(frames), "frames")
