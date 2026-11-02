# Records a few episodes of the trained PPO model as a GIF (offscreen MuJoCo rendering,
# works in WSL without a display).
# Usage: python script/record.py [--env maze2d-medium-v1] [--episodes 4] [--seed 1] [--out file.gif]
# By default, the video is saved to video/PPO_<env>.gif
import os, sys

# GLEW's LD_PRELOAD (needed for the window of test.py) makes offscreen rendering fail:
# restart this script without that variable
if "libGLEW" in os.environ.get("LD_PRELOAD", ""):
    env_vars = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
    os.execve(sys.executable, [sys.executable] + sys.argv, env_vars)

import argparse
import numpy as np, gym, d4rl, imageio, torch
REPO = os.path.dirname(os.path.abspath(__file__))           # script/
ROOT = os.path.dirname(REPO)                                 # repository root
sys.path.insert(0, REPO)
from ppo import PPO
from train import flatten_obs, top_down_camera

parser = argparse.ArgumentParser(description="Record the trained PPO agent as a GIF")
parser.add_argument("--env", default="maze2d-umaze-v1", help="maze2d-umaze-v1 / maze2d-medium-v1 / maze2d-large-v1")
parser.add_argument("--episodes", type=int, default=4, help="number of episodes recorded")
parser.add_argument("--seed", type=int, default=1, help="seed of the start positions")
parser.add_argument("--model_seed", type=int, default=1, help="random_seed used in training (model name)")
parser.add_argument("--run", type=int, default=0, help="run_num_pretrained used in training (model name)")
parser.add_argument("--out", default=None, help="output file (default: video/PPO_<env>.gif)")
args = parser.parse_args()

out = args.out or os.path.join(ROOT, "video", "PPO_{}.gif".format(args.env))
model_path = os.path.join(ROOT, "PPO_preTrained", args.env, "PPO_{}_{}_{}.pth".format(args.env, args.model_seed, args.run))
if not os.path.exists(model_path):
    sys.exit("model not found: {} (train it first with script/train.py and env_name = '{}')".format(model_path, args.env))

env = gym.make(args.env)
max_ep_len = env._max_episode_steps        # 300 / 600 / 800 depending on the maze
agent = PPO(env.observation_space.shape[0] + 2, env.action_space.shape[0], 3e-4, 1e-3, 0.995, 10, 0.2, True, 0.1)
agent.load(model_path)
env.reset(seed=args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

frame_every = max(3, max_ep_len // 100)   # ~100 frames per episode, whatever its length
frames = []
for ep in range(args.episodes):
    obs = env.reset(); state = flatten_obs(obs, env); total = 0
    env.step(np.zeros(2))  # places the goal marker (only updated in step)
    for t in range(max_ep_len):
        a = np.clip(agent.select_greedy_action(state), -1, 1)
        obs, r, done, _ = env.step(a); state = flatten_obs(obs, env); total += r
        if t % frame_every == 0:
            img = env.render(mode="rgb_array", width=360, height=360)
            if not frames:
                # first render: the camera exists, switch to a top-down view framed on the maze
                top_down_camera(env)
                img = env.render(mode="rgb_array", width=360, height=360)
            frames.append(img)
        if done: break
    print(f"episode {ep+1}: reward {total:.0f}, at goal at end {r > 0}")

os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
imageio.mimsave(out, frames, duration=0.05, loop=0)
print("saved", out, len(frames), "frames")
