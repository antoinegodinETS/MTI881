import os
import glob
import time
from datetime import datetime

import torch
import numpy as np

import gymnasium as gym
import gymnasium_robotics

from ppo import PPO
from train import flatten_obs

gym.register_envs(gymnasium_robotics)


#################################### Testing ###################################
def test():
    print("============================================================================================")

    ################## hyperparameters ##################

    env_name = "PointMaze_UMaze-v3"   # must match the env used in train.py
    continuing_task = False
    has_continuous_action_space = True
    max_ep_len = 300            # max timesteps in one episode
    action_std = 0.1            # set same std for action distribution which was used while saving

    render = True              # render environment on screen
    frame_delay = 0             # if required; add delay b/w frames

    total_test_episodes = 10    # total num of testing episodes

    K_epochs = 80               # update policy for K epochs
    eps_clip = 0.2              # clip parameter for PPO
    gamma = 0.99                # discount factor

    lr_actor = 0.0003           # learning rate for actor
    lr_critic = 0.001           # learning rate for critic

    #####################################################

    env = gym.make(env_name, max_episode_steps=max_ep_len, continuing_task=continuing_task,
                   reward_type="sparse", render_mode="human" if render else None)

    # state space dimension: observation (x, y, vx, vy) + desired_goal (gx, gy)
    state_dim = env.observation_space["observation"].shape[0] + env.observation_space["desired_goal"].shape[0]

    # action space dimension
    if has_continuous_action_space:
        action_dim = env.action_space.shape[0]
    else:
        action_dim = env.action_space.n

    # initialize a PPO agent
    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space, action_std)

    # preTrained weights directory

    random_seed = 0             #### set this to load a particular checkpoint trained on random seed
    run_num_pretrained = 0      #### set this to load a particular checkpoint num

    directory = "PPO_preTrained" + '/' + env_name + '/'
    checkpoint_path = directory + "PPO_{}_{}_{}.pth".format(env_name, random_seed, run_num_pretrained)
    print("loading network from : " + checkpoint_path)

    ppo_agent.load(checkpoint_path)

    print("--------------------------------------------------------------------------------------------")

    test_running_reward = 0
    test_successes = 0

    for ep in range(1, total_test_episodes+1):
        ep_reward = 0
        ep_success = False
        obs, _ = env.reset()
        state = flatten_obs(obs)

        for t in range(1, max_ep_len+1):
            action = ppo_agent.select_action(state)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, info = env.step(action)
            state = flatten_obs(obs)
            ep_reward += reward
            ep_success = ep_success or bool(info.get("success", False))

            if render:
                time.sleep(frame_delay)   # render_mode="human" draws each step automatically

            if terminated or truncated:
                break

        # clear buffer
        ppo_agent.buffer.clear()

        test_running_reward +=  ep_reward
        test_successes += int(ep_success)
        print('Episode: {} \t\t Reward: {} \t\t Success: {}'.format(ep, round(ep_reward, 2), ep_success))
        ep_reward = 0

    env.close()

    print("============================================================================================")

    avg_test_reward = test_running_reward / total_test_episodes
    avg_test_reward = round(avg_test_reward, 2)
    print("average test reward : " + str(avg_test_reward))
    print("success rate : " + str(round(test_successes / total_test_episodes, 2)))

    print("============================================================================================")


if __name__ == '__main__':

    test()
