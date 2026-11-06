"""Trajectory length of an evaluation episode: steps and distance from the start to the goal.

Shared by script/test_diffuser.py and script/test.py, which write the two columns of COLUMNS to their CSVs.
Pure bookkeeping on the observations and rewards: it draws no random numbers and does not change the episode.
"""
import numpy as np


# steps_to_goal: first step (1 = after the first action) with reward > 0, the criterion of the `reached` column;
# path_to_goal: distance travelled up to that step, the sum of the position displacements from the start.
# Both are empty when the episode never reaches the goal.
COLUMNS = ["steps_to_goal", "path_to_goal"]


class TrajectoryLength:
    def __init__(self, start):
        self.position = np.array(start[:2], dtype=float)
        self.travelled = 0.0
        self.steps_to_goal = None
        self.path_to_goal = None

    def step(self, t, obs, reward):
        # t: index of the step just taken (1-based), obs: observation after it, reward: its reward
        if self.steps_to_goal is not None:
            return
        position = np.array(obs[:2], dtype=float)
        self.travelled += float(np.linalg.norm(position - self.position))
        self.position = position
        if reward > 0:
            self.steps_to_goal = t
            self.path_to_goal = self.travelled

    def columns(self):
        if self.steps_to_goal is None:
            return ["", ""]
        return [self.steps_to_goal, self.path_to_goal]
