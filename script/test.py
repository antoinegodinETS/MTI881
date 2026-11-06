import os
import csv
import glob
import time
from datetime import datetime

import torch
import numpy as np

import gym
import d4rl  # registers the maze2d-* environments

from ppo import PPO
from train import flatten_obs, top_down_camera, ROOT
from random_goal_env import make_env, GOAL_SETS
import trajectory


#################################### Testing ###################################
def test(env_name="maze2d-umaze-v1", total_test_episodes=10, render=True, seed=None, out=None, goals=None,
         goal_weights=False):
    # env_name : must match the env used in train.py (or --env on the command line)
    # total_test_episodes : total num of testing episodes (or --episodes)
    # render : render environment on screen, needs a display: WSLg / X server (--no_render to disable)
    # seed : seed of the start positions (or --seed); None leaves them unseeded, as before
    # out : per-episode csv (or --out); written when out or seed is given
    # goals : None = fixed D4RL goal; "train" / "test" = a new goal every episode from that set (or --goals)
    # goal_weights : load the goal-conditioned weights PPO_<env>_goals_1_0.pth (or --goal_weights)
    print("============================================================================================")

    ################## hyperparameters ##################

    has_continuous_action_space = True
    max_ep_len = gym.spec(env_name).max_episode_steps   # episode length set by D4RL (umaze: 300, medium: 600, large: 800)
    action_std = 0.1            # unused for evaluation: the agent plays its mean action (no noise)

    frame_delay = 0.01          # if required; add delay b/w frames

    K_epochs = 10               # update policy for K epochs (not used for testing)
    eps_clip = 0.2              # clip parameter for PPO
    gamma = 0.995               # discount factor

    lr_actor = 0.0003           # learning rate for actor
    lr_critic = 0.001           # learning rate for critic

    #####################################################

    env = make_env(env_name, goals)

    # state space dimension: observation (x, y, vx, vy) + goal (gx, gy)
    state_dim = env.observation_space.shape[0] + 2

    # action space dimension
    if has_continuous_action_space:
        action_dim = env.action_space.shape[0]
    else:
        action_dim = env.action_space.n

    # initialize a PPO agent
    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space, action_std)

    # preTrained weights directory

    random_seed = 1             #### set this to load a particular checkpoint trained on random seed
    run_num_pretrained = 0      #### set this to load a particular checkpoint num

    directory = os.path.join(ROOT, "PPO_preTrained") + '/' + env_name + '/'
    model_name = env_name + ("_goals" if goal_weights else "")
    checkpoint_path = directory + "PPO_{}_{}_{}.pth".format(model_name, random_seed, run_num_pretrained)
    print("loading network from : " + checkpoint_path)
    if goals is not None:
        print("goals : a new {} goal every episode ({} cells)".format(goals, len(env.goal_cells)))

    ppo_agent.load(checkpoint_path)

    print("--------------------------------------------------------------------------------------------")

    if seed is not None:
        # same seeding as test_diffuser.py: a given seed gives the same start positions to both methods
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
        state = flatten_obs(obs, env)
        start = obs[:2].copy()
        path = trajectory.TrajectoryLength(start)

        for t in range(1, max_ep_len+1):
            action = ppo_agent.select_greedy_action(state)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            obs, reward, done, _ = env.step(action)
            state = flatten_obs(obs, env)
            ep_reward += reward
            ep_reached = ep_reached or reward > 0
            path.step(t, obs, reward)

            if render:
                env.render()
                if ep == 1 and t == 1:
                    # D4RL leaves the camera at an angle; switch to a top-down view of the maze
                    top_down_camera(env)
                time.sleep(frame_delay)

            if done:
                break

        # clear buffer
        ppo_agent.buffer.clear()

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
        row = [ep, start[0], start[1], ep_reward, ep_score, int(ep_success), int(ep_reached)] + path.columns()
        if goals is not None:
            row = [ep, goals, *env.goal_cell, *env.start_cell] + row[1:]
        rows.append(row)
        ep_reward = 0

    env.close()

    if out is None and seed is not None:
        if goals is None:
            out = os.path.join(ROOT, "PPO_logs", env_name, "eval_PPO_{}_{}_seed{}.csv".format(random_seed, run_num_pretrained, seed))
        else:
            out = os.path.join(ROOT, "PPO_logs", env_name, "generalization", "eval_PPO{}_{}_{}_{}_seed{}.csv".format(
                "_goals" if goal_weights else "", random_seed, run_num_pretrained, goals, seed))
    if out is not None:
        # same columns as the csv of test_diffuser.py, without plan_seconds
        header = ["episode", "start_x", "start_y", "reward", "score", "success", "reached"] + trajectory.COLUMNS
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
    print("average test reward : " + str(avg_test_reward))
    print("average normalized score : " + str(round(test_running_score / total_test_episodes, 1)))
    print("success rate (at goal at end) : " + str(round(test_successes / total_test_episodes, 2)))
    print("reached goal rate : " + str(round(test_reached / total_test_episodes, 2)))
    if out is not None:
        print("results saved in : " + out)

    print("============================================================================================")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO agent on D4RL Maze2D")
    parser.add_argument("--env", default="maze2d-umaze-v1", help="maze2d-umaze-v1 / maze2d-medium-v1 / maze2d-large-v1")
    parser.add_argument("--episodes", type=int, default=10, help="number of test episodes")
    parser.add_argument("--no_render", action="store_true", help="no window (no display needed)")
    parser.add_argument("--seed", type=int, default=None, help="seed of the start positions (default: unseeded)")
    parser.add_argument("--out", default=None, help="csv output (default with --seed: PPO_logs/<env>/eval_PPO_1_0_seed<seed>.csv)")
    parser.add_argument("--goals", choices=GOAL_SETS, default=None,
                        help="a new goal every episode from the train or held-out (test) goals of script/goal_split.json "
                             "(default: the fixed D4RL goal); default csv with --seed: PPO_logs/<env>/generalization/")
    parser.add_argument("--goal_weights", action="store_true",
                        help="load the goal-conditioned weights PPO_<env>_goals_1_0.pth (train.py --random_goals)")
    args = parser.parse_args()

    test(args.env, args.episodes, not args.no_render, args.seed, args.out, args.goals, args.goal_weights)
