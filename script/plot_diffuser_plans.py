import os
import argparse

import matplotlib
matplotlib.use("Agg")   # figures only, no window
import matplotlib.pyplot as plt

import numpy as np
import torch
import gym

from test_diffuser import ROOT, plan_params, controller_action  # same plans and same controller as the evaluation

import diffuser.utils as utils
from diffuser.datasets.d4rl import suppress_output
from diffuser.guides.policies import Policy
from diffuser.utils.rendering import MAZE_BOUNDS

WALL = 10                       # value of a wall in env.maze_arr
N_SAMPLES = 12

# start cells of each maze, and the diffusion steps t drawn by the denoising figure (first = noise, 0 = final plan)
CELLS = {
    'maze2d-umaze-v1': dict(
        executed=[(3, 1), (3, 3), (2, 3), (1, 3)],      # (3, 1) is the cell farthest from the goal
        sampled=[(3, 1), (3, 3)],
        denoising=(3, 1),
        panels=[64, 56, 48, 40, 32, 24, 16, 8, 4, 0],
    ),
    'maze2d-medium-v1': dict(
        # (1, 1) and (5, 1) are the farthest cells (10 cells); (5, 1), where both failures of the evaluation
        # started, has two routes of 10 cells to the goal, around the wall block in the middle: by row 3 or by row 6
        executed=[(1, 1), (5, 1), (1, 6), (6, 3)],
        sampled=[(5, 1)],
        denoising=(1, 1),
        panels=[256, 224, 192, 160, 128, 96, 64, 32, 16, 0],
    ),
    'maze2d-large-v1': dict(
        # (7, 1) is the farthest cell (18 cells, 3 failures of 3 in the evaluation); (1, 8) has two routes of
        # 11 cells to the goal, by the left (column 6) or by the right (column 10)
        executed=[(7, 1), (1, 1), (1, 8), (5, 4)],
        sampled=[(1, 8)],
        denoising=(7, 1),
        panels=[256, 224, 192, 160, 128, 96, 64, 32, 16, 0],
    ),
}


class PlanFigures:

    def __init__(self, env_name, logbase, epoch, seed, out):
        self.env_name = env_name
        self.seed = seed
        self.out = out
        self.env = gym.make(env_name)
        self.cells = CELLS[env_name]

        params = plan_params(env_name)
        path = "diffusion/H{}_T{}".format(params['horizon'], params['n_diffusion_steps'])
        experiment = utils.load_diffusion(logbase, env_name, path, epoch=epoch)
        self.renderer = experiment.renderer     # upstream Maze2dRenderer: gives the maze image and its frame
        self.diffusion = experiment.ema
        self.policy = Policy(self.diffusion, experiment.dataset.normalizer)
        self.normalizer = experiment.dataset.normalizer
        self.train_step = experiment.trainer.step
        self.checkpoint = experiment.epoch
        self.batch_size = params['batch_size']

    def tag(self):
        return "training step {}, seed {} (state_{}.pt)".format(
            format(self.train_step, ","), self.seed, self.checkpoint)

    def seed_all(self):
        self.env.reset(seed=self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def start(self, cell):
        # starts near the center of the cell, with D4RL's own noise
        self.env.reset()
        obs = self.env.unwrapped.reset_to_location(cell)
        target = self.env.unwrapped.get_target()
        cond = {0: obs, self.diffusion.horizon - 1: np.array([*target, 0, 0])}
        return obs, target, cond

    def sample_plans(self, cond, n):
        with suppress_output():
            _, samples = self.policy(cond, batch_size=n)
        return samples.observations

    def execute(self, obs, plan):
        # same open-loop rollout as test_diffuser.py: one plan, then follow it
        path = [obs[:2].copy()]
        rewards = []
        for t in range(self.env.spec.max_episode_steps):
            action = controller_action(plan, t, obs)
            action = np.clip(action, self.env.action_space.low, self.env.action_space.high)
            obs, reward, done, _ = self.env.step(action)
            path.append(obs[:2].copy())
            rewards.append(reward)
            if done:
                break
        return np.array(path), np.array(rewards)

    def to_axes(self, xy):
        # upstream convention (Maze2dRenderer.renders): integer positions are cell centers, x goes down, y goes right
        _, iscale, _, jscale = MAZE_BOUNDS[self.env_name]
        return (xy[..., 1] + .5) / jscale, (xy[..., 0] + .5) / iscale

    def draw_maze(self, ax):
        ax.imshow(self.renderer._background * .5, extent=self.renderer._extent, cmap=plt.cm.binary, vmin=0, vmax=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.axis("off")

    def draw_path(self, ax, xy):
        # color = time along the path, as upstream
        i, j = self.to_axes(xy)
        ax.plot(i, j, c="black", lw=.8, zorder=10)
        ax.scatter(i, j, c=plt.cm.jet(np.linspace(0, 1, len(xy))), s=9, zorder=20)

    def draw_ends(self, ax, start, target):
        i, j = self.to_axes(np.asarray(start))
        ax.scatter(i, j, marker="o", s=110, c="lime", edgecolors="black", zorder=30, label="start")
        i, j = self.to_axes(np.asarray(target))
        ax.scatter(i, j, marker="*", s=220, c="red", edgecolors="black", zorder=30, label="goal")

    def in_wall(self, xy):
        cells = np.rint(xy).astype(int)
        return self.env.unwrapped.maze_arr[cells[..., 0], cells[..., 1]] == WALL

    def route(self, plan):
        # cells crossed by a plan, without repeats in a row
        cells = [tuple(cell) for cell in np.rint(plan[:, :2]).astype(int).tolist()]
        return tuple(cell for k, cell in enumerate(cells) if k == 0 or cell != cells[k-1])

    def save(self, fig, name):
        os.makedirs(self.out, exist_ok=True)
        # umaze keeps its original file names; the other mazes have their name in the file name
        maze = "" if self.env_name == 'maze2d-umaze-v1' else self.env_name + "_"
        path = os.path.join(self.out, "{}{}_step{}_seed{}.png".format(maze, name, self.train_step, self.seed))
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print("saved : " + path)

    def plan_vs_executed(self):
        self.seed_all()
        executed = self.cells['executed']
        fig, axes = plt.subplots(2, len(executed), figsize=(3 * len(executed), 7.2))
        for column, cell in enumerate(executed):
            obs, target, cond = self.start(cell)
            plan = self.sample_plans(cond, self.batch_size)[0]
            path, rewards = self.execute(obs, plan)
            success = rewards[-1] > 0
            arrival = int(np.argmax(rewards > 0)) + 1 if (rewards > 0).any() else None
            for ax, xy in zip(axes[:, column], (plan, path)):
                self.draw_maze(ax)
                self.draw_path(ax, xy[:, :2])
                self.draw_ends(ax, obs[:2], target)
            axes[0, column].set_title("Plan from {} ({} steps)".format(cell, len(plan)), fontsize=10)
            reached = "at goal from step {}".format(arrival) if arrival else "never reached the goal"
            axes[1, column].set_title("Executed: {}\n{}\n{} steps at goal of {}".format(
                "success" if success else "failure", reached, int((rewards > 0).sum()), len(rewards)), fontsize=10)
            print("start {} : success {}, first at goal at step {}, {} steps at goal of {}, {} plan states in a wall".format(
                cell, success, arrival, int((rewards > 0).sum()), len(rewards), int(self.in_wall(plan[:, :2]).sum())))
        axes[0, 0].legend(loc="lower right", fontsize=8, framealpha=1)
        fig.suptitle("Diffuser plan and executed path, {} — {}".format(self.env_name, self.tag()))
        self.save(fig, "plan_vs_executed")

    def plan_samples(self, cell):
        self.seed_all()
        obs, target, cond = self.start(cell)
        plans = self.sample_plans(cond, N_SAMPLES)[:, :, :2]

        fig = plt.figure(figsize=(13, 6))
        grid = fig.add_gridspec(3, 7)
        ax = fig.add_subplot(grid[:, :3])
        self.draw_maze(ax)
        for plan in plans:
            ax.plot(*self.to_axes(plan), lw=1, alpha=.7, zorder=10)
        self.draw_ends(ax, obs[:2], target)
        ax.legend(loc="lower right", fontsize=8, framealpha=1)
        ax.set_title("The {} plans overlaid".format(N_SAMPLES), fontsize=10)
        for k, plan in enumerate(plans):
            ax = fig.add_subplot(grid[k // 4, 3 + k % 4])
            self.draw_maze(ax)
            self.draw_path(ax, plan)
            self.draw_ends(ax, obs[:2], target)

        # how much the plans really differ: spread between plans at the same plan step, and the cells they cross
        spread = np.linalg.norm(plans - plans.mean(axis=0), axis=2).mean(axis=0)
        routes = {self.route(plan) for plan in plans}
        walls = int(self.in_wall(plans).any(axis=1).sum())
        summary = "mean distance to the mean plan: {:.2f} cell (max {:.2f}); {} distinct cell sequence(s); {} plan(s) touching a wall".format(
            spread.mean(), spread.max(), len(routes), walls)
        fig.suptitle("{} sampled plans, same start {} and same goal, {} — {}\n{}".format(
            N_SAMPLES, cell, self.env_name, self.tag(), summary))
        self.save(fig, "plan_samples_start{}-{}".format(*cell))
        print("start {} : {}".format(cell, summary))
        for route in sorted(routes):
            print("  route : " + " ".join("{},{}".format(*c) for c in route))

    def denoising(self):
        self.seed_all()
        cell = self.cells['denoising']
        obs, target, cond = self.start(cell)
        conditions = self.policy._format_conditions(cond, 1)
        with suppress_output():
            _, chain = self.diffusion(conditions, return_diffusion=True)
        chain = utils.to_np(chain)[0, :, :, self.policy.action_dim:]    # [ diffusion steps + 1 x horizon x observation_dim ]
        n_steps = len(chain) - 1

        panels = self.cells['panels']
        rows = 2
        columns = len(panels) // rows
        fig, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 5.6))
        for ax, t in zip(axes.flat, panels):
            # unnormalize also clips the noise to the limits of the dataset: the first panels stay inside the frame
            with suppress_output():
                plan = self.normalizer.unnormalize(chain[n_steps - t], 'observations')
            self.draw_maze(ax)
            self.draw_path(ax, plan[:, :2])
            self.draw_ends(ax, obs[:2], target)
            ax.set_title("t = {}".format(t) + (" (noise)" if t == n_steps else " (final plan)" if t == 0 else ""), fontsize=10)
        fig.suptitle("Denoising of a plan from {}, {} — {}\n"
                     "points outside the dataset limits are clipped to those limits for display".format(cell, self.env_name, self.tag()))
        self.save(fig, "denoising_start{}-{}".format(*cell))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Draw the plans of a trained Diffuser model on the maze")
    parser.add_argument("--env", default="maze2d-umaze-v1", choices=sorted(CELLS), help="maze, and so the model drawn")
    parser.add_argument("--logbase", default=os.path.join(ROOT, "Diffuser_preTrained"), help="folder of the checkpoints")
    parser.add_argument("--epoch", default="latest", help="checkpoint label, the N of state_N.pt")
    parser.add_argument("--seed", type=int, default=1, help="seed of the start positions and of the plans")
    parser.add_argument("--out", default=os.path.join(ROOT, "figures"), help="folder of the PNG files")
    args = parser.parse_args()

    figures = PlanFigures(args.env, args.logbase, args.epoch, args.seed, args.out)
    print("checkpoint : state_{}.pt, saved at training step {}".format(figures.checkpoint, figures.train_step))
    figures.plan_vs_executed()
    for cell in figures.cells['sampled']:
        figures.plan_samples(cell)
    figures.denoising()
