import os
import glob
import time
from datetime import datetime

import torch
import numpy as np

import gym
import d4rl  # registers the maze2d-* environments

from ppo import PPO
from random_goal_env import make_env, SPLIT_PATH


# repo root (parent of script/): logs and models live there, wherever the script is launched from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def top_down_camera(env):
    # top-down view framing the whole maze: wall (i, j) sits at world (i+1, j+1), 1 unit wide
    rows, cols = env.unwrapped.maze_arr.shape
    cam = env.unwrapped.viewer.cam
    cam.lookat[:] = [(rows + 1) / 2, (cols + 1) / 2, 0]
    cam.elevation, cam.azimuth = -90, 90
    cam.distance = (max(rows, cols) + 0.6) / 0.828    # 0.828 = 2 * tan(45 deg field of view / 2)


def flatten_obs(obs, env):
    # maze2d observes [x, y, vx, vy]; append the goal so the policy sees [x, y, vx, vy, goal_x, goal_y]
    return np.concatenate([obs, env.unwrapped.get_target()]).astype(np.float32)

################################### Training ###################################
def train(env_name="maze2d-medium-v1", max_training_timesteps=int(1e6), random_goals=False):
    # env_name : D4RL Maze2D, maze2d-umaze-v1 / maze2d-medium-v1 / maze2d-large-v1 (or --env on the command line)
    # max_training_timesteps : break training loop if timeteps > max_training_timesteps (or --steps)
    # random_goals : goal-conditioned training (or --random_goals): a new goal every episode, drawn from the
    #                train goals of script/goal_split.json; logs and weights get their own names (see below)
    print("============================================================================================")

    ####### initialize environment hyperparameters ######
    has_continuous_action_space = True  # continuous action space; else discrete

    # episode length set by D4RL (umaze: 300, medium: 600, large: 800), read from the env so it always matches
    max_ep_len = gym.spec(env_name).max_episode_steps

    print_freq = max_ep_len * 10        # print avg reward in the interval (in num timesteps)
    log_freq = max_ep_len * 2           # log avg reward in the interval (in num timesteps)
    save_model_freq = int(1e5)          # save model frequency (in num timesteps)

    action_std = 0.6                    # starting std for action distribution (Multivariate Normal)
    action_std_decay_rate = 0.05        # linearly decay action_std (action_std = action_std - action_std_decay_rate)
    min_action_std = 0.1                # minimum action_std (stop decay after action_std <= min_action_std)
    action_std_decay_freq = int(2.5e5)  # action_std decay frequency (in num timesteps)
    #####################################################

    ## Note : print/log frequencies should be > than max_ep_len

    ################ PPO hyperparameters ################
    # values chosen by a sweep on maze2d-umaze (5 seeds x 300k steps): this set reached the goal
    # and stayed there from all 7 start cells on every seed; the original 1200 / 80 / 0.99 did not
    update_timestep = 4096      # update policy every n timesteps (bigger batches: more successes per update)
    K_epochs = 10               # update policy for K epochs in one PPO update (80 overfitted tiny batches)
    minibatch_size = 64         # each epoch is split into shuffled minibatches of this size
    gae_lambda = 0.95           # GAE: trade-off between noisy real returns (1.0) and critic estimates (0.0)

    eps_clip = 0.2          # clip parameter for PPO
    gamma = 0.995           # discount factor (far start cells are 150+ steps from the goal)

    lr_actor = 0.0003       # learning rate for actor network
    lr_critic = 0.001       # learning rate for critic network

    random_seed = 1         # set random seed if required (0 = no random seed)
    #####################################################

    print("training environment name : " + env_name)

    # sparse reward: 1 on every step the agent is within 0.5 of the goal, else 0.
    # The episode never ends at the goal; it stops after max_ep_len steps.
    # With random_goals, the goal moves to a train goal of the split at every reset (script/random_goal_env.py).
    env = make_env(env_name, "train" if random_goals else None)
    if random_goals:
        print("goal-conditioned training : {} train goals from {}".format(len(env.goal_cells), SPLIT_PATH))

    # state space dimension: observation (x, y, vx, vy) + goal (gx, gy)
    state_dim = env.observation_space.shape[0] + 2

    # action space dimension
    if has_continuous_action_space:
        action_dim = env.action_space.shape[0]
    else:
        action_dim = env.action_space.n

    ###################### logging ######################

    #### log files for multiple runs are NOT overwritten
    log_dir = os.path.join(ROOT, "PPO_logs")
    if not os.path.exists(log_dir):
          os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/'
    if random_goals:
        log_dir = log_dir + 'random_goals/'     # own folder: own run numbering, fixed-goal logs untouched
    if not os.path.exists(log_dir):
          os.makedirs(log_dir)

    #### get number of log files in log directory
    run_num = 0
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    #### create new log file for each run
    log_f_name = log_dir + '/PPO_' + env_name + ("_goals" if random_goals else "") + "_log_" + str(run_num) + ".csv"

    print("current logging run number for " + env_name + " : ", run_num)
    print("logging at : " + log_f_name)
    #####################################################

    ################### checkpointing ###################
    run_num_pretrained = 0      #### change this to prevent overwriting weights in same env_name folder

    directory = os.path.join(ROOT, "PPO_preTrained")
    if not os.path.exists(directory):
          os.makedirs(directory)

    directory = directory + '/' + env_name + '/'
    if not os.path.exists(directory):
          os.makedirs(directory)


    # goal-conditioned weights: PPO_<env>_goals_<seed>_<run>.pth, never the provided fixed-goal PPO_<env>_<seed>_<run>.pth
    model_name = env_name + ("_goals" if random_goals else "")
    checkpoint_path = directory + "PPO_{}_{}_{}.pth".format(model_name, random_seed, run_num_pretrained)
    print("save checkpoint path : " + checkpoint_path)
    #####################################################


    ############# print all hyperparameters #############
    print("--------------------------------------------------------------------------------------------")
    print("max training timesteps : ", max_training_timesteps)
    print("max timesteps per episode : ", max_ep_len)
    print("model saving frequency : " + str(save_model_freq) + " timesteps")
    print("log frequency : " + str(log_freq) + " timesteps")
    print("printing average reward over episodes in last : " + str(print_freq) + " timesteps")
    print("--------------------------------------------------------------------------------------------")
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)
    print("--------------------------------------------------------------------------------------------")
    if has_continuous_action_space:
        print("Initializing a continuous action space policy")
        print("--------------------------------------------------------------------------------------------")
        print("starting std of action distribution : ", action_std)
        print("decay rate of std of action distribution : ", action_std_decay_rate)
        print("minimum std of action distribution : ", min_action_std)
        print("decay frequency of std of action distribution : " + str(action_std_decay_freq) + " timesteps")
    else:
        print("Initializing a discrete action space policy")
    print("--------------------------------------------------------------------------------------------")
    print("PPO update frequency : " + str(update_timestep) + " timesteps")
    print("PPO K epochs : ", K_epochs)
    print("PPO minibatch size : ", minibatch_size)
    print("GAE lambda : ", gae_lambda)
    print("PPO epsilon clip : ", eps_clip)
    print("discount factor (gamma) : ", gamma)
    print("--------------------------------------------------------------------------------------------")
    print("optimizer learning rate actor : ", lr_actor)
    print("optimizer learning rate critic : ", lr_critic)
    if random_seed:
        print("--------------------------------------------------------------------------------------------")
        print("setting random seed to ", random_seed)
        torch.manual_seed(random_seed)
        env.reset(seed=random_seed)
        env.action_space.seed(random_seed)
        np.random.seed(random_seed)
    #####################################################

    print("============================================================================================")

    ################# training procedure ################

    # initialize a PPO agent
    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space, action_std,
                    gae_lambda, minibatch_size)

    # track total training time
    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)

    print("============================================================================================")

    # logging file
    log_f = open(log_f_name,"w+")
    # success_rate = at the goal on the last step; reached_rate = touched the goal at least once
    log_f.write('episode,timestep,reward,success_rate,reached_rate\n')

    # printing and logging variables
    print_running_reward = 0
    print_running_episodes = 0

    log_running_reward = 0
    log_running_episodes = 0

    print_running_success = 0
    log_running_success = 0

    print_running_reached = 0
    log_running_reached = 0

    time_step = 0
    i_episode = 0

    # training loop
    while time_step <= max_training_timesteps:

        obs = env.reset()
        state = flatten_obs(obs, env)
        current_ep_reward = 0
        ep_reached = False

        for t in range(1, max_ep_len+1):

            # select action with policy
            action = ppo_agent.select_action(state)
            # the Gaussian policy can sample outside [-1, 1]; clip before sending to the env
            action = np.clip(action, env.action_space.low, env.action_space.high)
            obs, reward, done, info = env.step(action)
            state = flatten_obs(obs, env)
            ep_reached = ep_reached or reward > 0

            # maze2d never really ends: done only comes from the time limit (a truncation), so the
            # update bootstraps from the critic there instead of treating it as the end of the task
            truncated = info.get("TimeLimit.truncated", False) or (t == max_ep_len and not done)
            ppo_agent.store_transition(reward, state, done and not truncated, truncated)

            time_step +=1
            current_ep_reward += reward

            # update PPO agent
            if time_step % update_timestep == 0:
                ppo_agent.update()

            # if continuous action space; then decay action std of ouput action distribution
            if has_continuous_action_space and time_step % action_std_decay_freq == 0:
                ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

            # log in logging file
            if time_step % log_freq == 0:

                # log average reward till last episode
                log_avg_reward = log_running_reward / log_running_episodes
                log_avg_reward = round(log_avg_reward, 4)
                log_success_rate = round(log_running_success / log_running_episodes, 4)
                log_reached_rate = round(log_running_reached / log_running_episodes, 4)

                log_f.write('{},{},{},{},{}\n'.format(i_episode, time_step, log_avg_reward, log_success_rate, log_reached_rate))
                log_f.flush()

                log_running_reward = 0
                log_running_episodes = 0
                log_running_success = 0
                log_running_reached = 0

            # printing average reward
            if time_step % print_freq == 0:

                # print average reward till last episode
                print_avg_reward = print_running_reward / print_running_episodes
                print_avg_reward = round(print_avg_reward, 2)
                print_success_rate = round(print_running_success / print_running_episodes, 2)
                print_reached_rate = round(print_running_reached / print_running_episodes, 2)

                print("Episode : {} \t Timestep : {} \t Average Reward : {} \t Success (at goal at end) : {} \t Reached goal : {}".format(
                    i_episode, time_step, print_avg_reward, print_success_rate, print_reached_rate))

                print_running_reward = 0
                print_running_episodes = 0
                print_running_success = 0
                print_running_reached = 0

            # save model weights
            if time_step % save_model_freq == 0:
                print("--------------------------------------------------------------------------------------------")
                print("saving model at : " + checkpoint_path)
                ppo_agent.save(checkpoint_path)
                print("model saved")
                print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
                print("--------------------------------------------------------------------------------------------")

            # break; if the episode is over
            if done:
                break

        print_running_reward += current_ep_reward
        print_running_episodes += 1

        log_running_reward += current_ep_reward
        log_running_episodes += 1

        # success = still at the goal on the last step (reward of the last step > 0)
        ep_success = reward > 0
        print_running_success += int(ep_success)
        log_running_success += int(ep_success)
        print_running_reached += int(ep_reached)
        log_running_reached += int(ep_reached)

        i_episode += 1

    log_f.close()
    env.close()

    # print total training time
    print("============================================================================================")
    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print("============================================================================================")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Train PPO on D4RL Maze2D")
    parser.add_argument("--env", default="maze2d-medium-v1", help="maze2d-umaze-v1 / maze2d-medium-v1 / maze2d-large-v1")
    parser.add_argument("--steps", type=int, default=None,
                        help="total training timesteps (default: 1e6, or 5e6 with --random_goals)")
    parser.add_argument("--random_goals", action="store_true",
                        help="goal-conditioned training: a new train goal of script/goal_split.json every episode; "
                             "weights PPO_preTrained/<env>/PPO_<env>_goals_1_0.pth, logs PPO_logs/<env>/random_goals/")
    args = parser.parse_args()

    # LONGER DEFAULT RUN for --random_goals (not tuned): one goal among up to 34 instead of a single one,
    # while the fixed-goal run already needs 1e6 steps; --steps overrides it
    steps = args.steps if args.steps is not None else int(5e6) if args.random_goals else int(1e6)
    train(args.env, steps, args.random_goals)
