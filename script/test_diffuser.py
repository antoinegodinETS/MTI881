import os
import sys
import csv
import time

import torch
import numpy as np

import gym
import d4rl  # registers the maze2d-* environments

# repo root (parent of script/): the vendored Diffuser code lives there, wherever the script is launched from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "diffuser"))   # upstream code, see third_party/diffuser/UPSTREAM.md

import config.maze2d as maze2d_config
import diffuser.utils as utils
from diffuser.datasets.d4rl import suppress_output
from diffuser.guides.policies import Policy

from random_goal_env import make_env, GOAL_SETS
import trajectory


def plan_params(env_name):
    # planning hyperparameters of config/maze2d.py: base values, then the overrides of this maze
    params = dict(maze2d_config.base['plan'])
    params.update(getattr(maze2d_config, env_name.replace('-', '_'), {}).get('plan', {}))
    return params


def controller_action(sequence, t, obs):
    # upstream controller (scripts/plan_maze2d.py): follow the planned states, then stay on the last one
    if t < len(sequence) - 1:
        next_waypoint = sequence[t+1]
    else:
        next_waypoint = sequence[-1].copy()
        next_waypoint[2:] = 0
    return next_waypoint[:2] - obs[:2] + (next_waypoint[2:] - obs[2:])


#################################### Testing ###################################
def test(env_name="maze2d-umaze-v1", total_test_episodes=10, logbase=None, epoch="latest", seed=1, out=None, goals=None):
    # env_name : must match the env of the model (or --env on the command line)
    # total_test_episodes : total num of testing episodes (or --episodes)
    # logbase : folder of the checkpoints given to script/train_diffuser.py (or --logbase)
    # epoch : checkpoint label, the N of state_N.pt, "latest" for the last one (or --epoch)
    # goals : None = fixed D4RL goal; "train" / "test" = a new goal every episode from that set (or --goals).
    #         No retraining: the plan is conditioned on the episode's goal like on the fixed one.
    print("============================================================================================")

    max_ep_len = gym.spec(env_name).max_episode_steps   # episode length set by D4RL (umaze: 300, medium: 600, large: 800)

    env = make_env(env_name, goals)
    if goals is not None:
        print("goals : a new {} goal every episode ({} cells)".format(goals, len(env.goal_cells)))

    params = plan_params(env_name)
    diffusion_loadpath = "diffusion/H{}_T{}".format(params['horizon'], params['n_diffusion_steps'])
    print("loading diffusion model from : " + os.path.join(logbase, env_name, diffusion_loadpath))

    diffusion_experiment = utils.load_diffusion(logbase, env_name, diffusion_loadpath, epoch=epoch)
    diffusion = diffusion_experiment.ema
    policy = Policy(diffusion, diffusion_experiment.dataset.normalizer)
    train_step = diffusion_experiment.trainer.step
    print("checkpoint : state_{}.pt, saved at training step {}".format(diffusion_experiment.epoch, train_step))

    print("--------------------------------------------------------------------------------------------")

    env.reset(seed=seed); np.random.seed(seed); torch.manual_seed(seed)

    test_running_reward = 0
    test_successes = 0
    test_reached = 0
    test_running_score = 0
    rows = []

    for ep in range(1, total_test_episodes+1):
        ep_reward = 0
        ep_reached = False
        obs = env.reset()
        start = obs[:2].copy()

        # set conditioning: first state = current state, last state = goal at rest
        target = env.unwrapped.get_target()
        cond = {0: obs, diffusion.horizon - 1: np.array([*target, 0, 0])}

        # the open-loop plan is good enough for maze2d (upstream): plan once, at the start of the episode
        plan_start = time.time()
        with suppress_output():
            _, samples = policy(cond, batch_size=params['batch_size'])
        plan_time = time.time() - plan_start
        sequence = samples.observations[0]
        path = trajectory.TrajectoryLength(start)

        for t in range(1, max_ep_len+1):
            action = controller_action(sequence, t-1, obs)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            obs, reward, done, _ = env.step(action)
            ep_reward += reward
            ep_reached = ep_reached or reward > 0
            path.step(t, obs, reward)

            if done:
                break

        test_running_reward +=  ep_reward
        # D4RL normalized score: 0 = random policy, 100 = expert (the metric reported by Diffuser)
        ep_score = 100 * env.get_normalized_score(ep_reward)
        # success = still at the goal on the last step; reached = touched the goal at least once
        ep_success = reward > 0
        test_successes += int(ep_success)
        test_reached += int(ep_reached)
        test_running_score += ep_score
        print('Episode: {} \t Reward: {} \t Score: {} \t Success (at goal at end): {} \t Reached goal: {} \t Steps to goal: {}'.format(
            ep, round(ep_reward, 2), round(ep_score, 1), ep_success, ep_reached, path.steps_to_goal))
        row = [ep, start[0], start[1], ep_reward, ep_score, int(ep_success), int(ep_reached), plan_time] + path.columns()
        if goals is not None:
            row = [ep, goals, *env.goal_cell, *env.start_cell] + row[1:]
        rows.append(row)

    env.close()

    if goals is None:
        out = out or os.path.join(ROOT, "Diffuser_logs", env_name, "eval_step{}_seed{}.csv".format(train_step, seed))
    else:
        out = out or os.path.join(ROOT, "Diffuser_logs", env_name, "generalization",
                                  "eval_step{}_{}_seed{}.csv".format(train_step, goals, seed))
    header = ["episode", "start_x", "start_y", "reward", "score", "success", "reached", "plan_seconds"] + trajectory.COLUMNS
    if goals is not None:
        header = ["episode", "goal_set", "goal_cell_x", "goal_cell_y", "start_cell_x", "start_cell_y"] + header[1:]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print("============================================================================================")

    avg_test_reward = test_running_reward / total_test_episodes
    avg_test_reward = round(avg_test_reward, 2)
    print("episodes : " + str(total_test_episodes) + " (training step " + str(train_step) + ", seed " + str(seed) + ")")
    print("average test reward : " + str(avg_test_reward))
    print("average normalized score : " + str(round(test_running_score / total_test_episodes, 1)))
    print("success rate (at goal at end) : " + str(round(test_successes / total_test_episodes, 2)))
    print("reached goal rate : " + str(round(test_reached / total_test_episodes, 2)))
    print("results saved in : " + out)

    print("============================================================================================")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Plan with a trained Diffuser model and evaluate it on D4RL Maze2D")
    parser.add_argument("--env", default="maze2d-umaze-v1", help="maze2d-umaze-v1 / maze2d-medium-v1 / maze2d-large-v1")
    parser.add_argument("--episodes", type=int, default=10, help="number of test episodes")
    parser.add_argument("--logbase", default=os.path.join(ROOT, "Diffuser_preTrained"), help="folder of the checkpoints")
    parser.add_argument("--epoch", default="latest", help="checkpoint label, the N of state_N.pt (default: last one)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the start positions and of the plans")
    parser.add_argument("--out", default=None, help="csv output (default: Diffuser_logs/<env>/eval_step<step>_seed<seed>.csv)")
    parser.add_argument("--goals", choices=GOAL_SETS, default=None,
                        help="a new goal every episode from the train or held-out (test) goals of script/goal_split.json "
                             "(default: the fixed D4RL goal); default csv: Diffuser_logs/<env>/generalization/")
    args = parser.parse_args()

    test(args.env, args.episodes, args.logbase, args.epoch, args.seed, args.out, args.goals)
