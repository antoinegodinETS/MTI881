"""Sanity checks of the variable-goal Maze2D (script/random_goal_env.py), a few seconds on CPU.

    python script/check_random_goal_env.py

Checks, on the three mazes: the split is reproducible and well formed, goals land in the requested set, the start
cell differs from the goal cell, a seed gives the same goals and starts, and reward and success follow the moved goal.
"""
import numpy as np

import gym

from random_goal_env import (ENVS, GOAL_SETS, RandomGoalEnv, load_split, make_all_splits, make_env, open_cells,
                             d4rl_goal_cell, reachable_from, to_cell, SPLIT_PATH)

RESETS = 300


def check_split():
    split = load_split()
    assert split == make_all_splits(), "goal split differs from a fresh generation: " + SPLIT_PATH
    for env_name in ENVS:
        maze = split["mazes"][env_name]
        train = {tuple(cell) for cell in maze["train"]}
        test = {tuple(cell) for cell in maze["test"]}
        env = gym.make(env_name)
        cells = set(open_cells(env))
        goal = d4rl_goal_cell(env)
        reachable = reachable_from(env.unwrapped.maze_arr, goal)
        env.close()
        assert not train & test, env_name + ": train and held-out goals overlap"
        assert train | test == cells, env_name + ": the split does not cover every open cell"
        assert goal in train and goal not in test, env_name + ": the D4RL goal must be a train goal"
        assert test <= reachable, env_name + ": unreachable held-out goal"
        assert abs(len(test) / len(cells) - 0.25) < 0.05, env_name + ": held-out share far from 25 %"
        print("{} : split ok, {} train / {} held-out goals".format(env_name, len(train), len(test)))


def check_resets(env_name, goal_set):
    allowed = {tuple(cell) for cell in load_split()["mazes"][env_name][goal_set]}
    env = make_env(env_name, goal_set)
    assert isinstance(env, RandomGoalEnv)
    goals, starts = set(), set()
    env.reset(seed=1)
    for _ in range(RESETS):
        obs = env.reset()
        assert env.goal_cell in allowed, "{} {}: goal {} outside the set".format(env_name, goal_set, env.goal_cell)
        assert np.array_equal(env.unwrapped.get_target(), np.array(env.goal_cell, dtype=float)), "target not moved"
        assert env.start_cell == to_cell(obs[:2]) != env.goal_cell, "start on the goal cell"
        goals.add(env.goal_cell)
        starts.add(env.start_cell)
    # with RESETS draws, every goal of the set and every open cell as a start should have come up
    assert goals == allowed, "{} {}: goals never drawn: {}".format(env_name, goal_set, allowed - goals)
    assert starts == set(open_cells(env)), "{} {}: start cells never drawn".format(env_name, goal_set)
    env.close()


def check_seeding(env_name):
    def sequence(seed):
        env = make_env(env_name, "train")
        env.reset(seed=seed)
        seq = []
        for _ in range(20):
            obs = env.reset()
            seq.append((env.goal_cell, tuple(np.round(obs, 8))))
        env.close()
        return seq
    assert sequence(3) == sequence(3), env_name + ": a seed does not reproduce goals and starts"
    assert sequence(3) != sequence(4), env_name + ": two seeds give the same episodes"


def check_reward_follows_goal(env_name):
    # put the ball on the moved goal at the last step: reward 1 there (success), 0 on the original D4RL goal
    env = make_env(env_name, "test")
    max_ep_len = gym.spec(env_name).max_episode_steps
    env.reset(seed=2)
    goal = np.array(env.goal_cell, dtype=float)
    original = np.array(d4rl_goal_cell(env), dtype=float)
    assert not np.array_equal(goal, original), "a held-out goal equals the D4RL goal"
    zero = np.zeros(2)
    inner = env.unwrapped
    for t in range(1, max_ep_len + 1):
        if t == max_ep_len - 1:
            inner.set_state(original, np.zeros(2))
            _, reward, _, _ = env.step(zero)
            assert reward == 0.0, "reward still given at the original D4RL goal"
            continue
        if t == max_ep_len:
            inner.set_state(goal, np.zeros(2))
        _, reward, done, _ = env.step(zero)
        if done:
            break
    assert t == max_ep_len and done, "episode length changed"
    assert reward == 1.0, "no reward at the moved goal on the last step: success would be 0"
    env.close()


def main():
    check_split()
    for env_name in ENVS:
        for goal_set in GOAL_SETS:
            check_resets(env_name, goal_set)
        check_seeding(env_name)
        check_reward_follows_goal(env_name)
        print("{} : goals in their set, start != goal, seeding reproducible, reward follows the goal".format(env_name))
    print("all checks passed")


if __name__ == '__main__':
    main()
