"""Research question 3, multimodality: how often each route is used from starts that have two routes to the goal.

A route is a homotopy class of paths from the start cell to the D4RL goal cell: two paths take the same route when
one can be bent into the other without crossing a wall. It is read on the cells a path crosses, as follows.

- Obstacles: the wall blocks that do not touch the outer wall (8-neighbourhood, because two wall cells that touch
  by a corner leave no gap the ball can pass). Only they can split paths into routes.
- Cuts: each obstacle gets one vertical cut, a line along cell edges from the obstacle to another wall block (the
  outer wall or an obstacle already linked to it). A path that steps from one cell to the next across a cut writes
  a letter: the obstacle and the direction of the step. The route is the word of these letters, after removing
  each letter followed by its inverse (crossing a cut and coming straight back). Two paths have the same word
  exactly when they take the same route; the word tells which side of each obstacle the path passes.
- Two-route starts: the open cells from which at least two routes reach the goal with a length (in cell steps)
  at most the shortest path plus a tolerance (--tolerance, default 6; 0 = equal length). The routes found this way are
  the candidate routes of the start.
- Cells of a position: D4RL builds wall (i, j) at world (i + 1, j + 1) and the ball body at world (1.2, 1.2) plus
  the observed position, so cell (i, j) covers the observed positions [i - 0.7, i + 0.3] on each axis: the cell of
  a position is round(position + 0.2). (script/plot_diffuser_plans.py and the upstream renderer round without the
  0.2 shift, a display convention; with it, a physical rollout never lands in a wall cell.)
- Classifying a plan or an executed path: its positions are resampled every 0.05 cell and turned into cells.
  A path that enters a wall cell and leaves it to a neighbour (4- or 8-neighbourhood) of the open cell it came from
  only clips a wall corner: the wall cells are dropped. Any other wall crossing, or a diagonal step between two wall
  cells, is a crossing through a wall: category "through_wall". Otherwise the word of the path is compared with
  the candidate routes of its start; no match (a longer detour, a loop around an obstacle) is category "other".
  An executed PPO path is cut at its first step at the goal; one that never reaches the goal is "no_goal".

Diffuser: N plans per start, sampled in one batch from one start state (as script/plot_diffuser_plans.py), with
the planning parameters of the evaluation. PPO: N stochastic episodes per start from the same start state, actions
drawn from the policy's Gaussian with the exploration std of its last 250 k training steps (0.45, --ppo_std);
the greedy policy is deterministic, so it is run once per start and its route is reported apart.

    CUDA_VISIBLE_DEVICES= python script/count_routes.py --env maze2d-medium-v1 \
        --logbase cluster_runs/medium_steps2000000_seed1 --epoch 1980000 --samples 40 --tolerance 6 --seed 1
"""
import os
import csv
import time
import argparse
from collections import deque, Counter

import numpy as np

WALL = 10                       # value of a wall in env.maze_arr
RESAMPLE = .05                  # cell, spacing of the resampled path before rounding to cells
CELL_OFFSET = .2                # observed position + 0.2 = position in the wall grid (see the docstring)
PPO_STD = .45                   # std of train.py from 750 k to 1 M steps (0.6, minus 0.05 every 250 k steps)

VMAX = 2 / 3                    # largest minority fraction with three routes

THROUGH_WALL = "through_wall"
OTHER = "other"
NO_GOAL = "no_goal"


################################ maze topology ################################
class MazeRoutes:

    def __init__(self, maze_arr):
        self.wall = np.asarray(maze_arr) == WALL
        self.rows, self.cols = self.wall.shape
        self.component = self._wall_components()
        self.border = self.component[0, 0]          # the outer wall
        self.obstacles = sorted(set(self.component[self.wall].tolist()) - {self.border})
        self.cuts = self._make_cuts()               # {(row, left column): obstacle}, crossing (row, c-1) <-> (row, c)

    def is_open(self, cell):
        i, j = cell
        return 0 <= i < self.rows and 0 <= j < self.cols and not self.wall[i, j]

    def _wall_components(self):
        # 8-connected components of the wall cells, -1 on open cells
        component = -np.ones(self.wall.shape, dtype=int)
        label = 0
        for start in zip(*np.nonzero(self.wall)):
            if component[start] >= 0:
                continue
            component[start] = label
            queue = deque([start])
            while queue:
                i, j = queue.popleft()
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        n = (i + di, j + dj)
                        if 0 <= n[0] < self.rows and 0 <= n[1] < self.cols and self.wall[n] and component[n] < 0:
                            component[n] = label
                            queue.append(n)
            label += 1
        return component

    def _candidate_cuts(self, obstacle):
        # vertical lines along the left edge of an obstacle cell, going up or down until the first wall cell on
        # either side of the line; returns (edges, wall block reached)
        for i, j in zip(*np.nonzero(self.component == obstacle)):
            for step in (-1, 1):
                edges, k = [], i + step
                while not (self.wall[k, j - 1] or self.wall[k, j]):
                    edges.append((k, j))
                    k += step
                reached = self.component[k, j - 1] if self.wall[k, j - 1] else self.component[k, j]
                if edges and reached != obstacle:
                    yield edges, reached

    def _make_cuts(self):
        # link every obstacle to the outer wall through a tree of non-overlapping cuts
        cuts, linked = {}, {self.border}
        while len(linked) < len(self.obstacles) + 1:
            progress = False
            for obstacle in self.obstacles:
                if obstacle in linked:
                    continue
                options = [edges for edges, reached in self._candidate_cuts(obstacle)
                           if reached in linked and not any(e in cuts for e in edges)]
                if options:
                    for edge in min(options, key=len):
                        cuts[edge] = obstacle
                    linked.add(obstacle)
                    progress = True
            if not progress:
                raise RuntimeError("no cut links every obstacle to the outer wall")
        return cuts

    def letter(self, a, b):
        # letter written by a 4-neighbour step a -> b: (obstacle, +1 rightward / -1 leftward), or None
        if a[0] != b[0] or abs(a[1] - b[1]) != 1:
            return None
        j = max(a[1], b[1])
        obstacle = self.cuts.get((a[0], j))
        return None if obstacle is None else (obstacle, 1 if b[1] > a[1] else -1)

    @staticmethod
    def push(word, letter):
        if letter is None:
            return word
        if word and word[-1] == (letter[0], -letter[1]):
            return word[:-1]
        return word + (letter,)

    def word(self, cells):
        word = ()
        for a, b in zip(cells, cells[1:]):
            word = self.push(word, self.letter(a, b))
        return word

    def neighbours(self, cell):
        i, j = cell
        for n in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if self.is_open(n):
                yield n

    def distance(self, start, goal):
        dist, queue = {start: 0}, deque([start])
        while queue:
            cell = queue.popleft()
            for n in self.neighbours(cell):
                if n not in dist:
                    dist[n] = dist[cell] + 1
                    queue.append(n)
        return dist.get(goal)

    def routes(self, start, goal, tolerance=0):
        # {word: shortest length} of the routes from start to goal at most `tolerance` steps longer than the
        # shortest path: breadth-first search on (cell, word)
        limit = self.distance(start, goal) + tolerance
        seen, queue, found = {(start, ())}, deque([(start, (), 0)]), {}
        while queue:
            cell, word, d = queue.popleft()
            if cell == goal:
                found.setdefault(word, d)
            if d == limit:
                continue
            for n in self.neighbours(cell):
                state = (n, self.push(word, self.letter(cell, n)))
                if state not in seen:
                    seen.add(state)
                    queue.append((*state, d + 1))
        return found

    def cell_path(self, xy, offset=CELL_OFFSET):
        # cells crossed by a continuous path, or None if it crosses a wall (see the module docstring)
        xy = np.asarray(xy, dtype=float)[:, :2]
        dense = [xy[0]]
        for a, b in zip(xy, xy[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / RESAMPLE)))
            dense.extend(a + (b - a) * k / n for k in range(1, n + 1))
        cells = [tuple(c) for c in np.rint(np.array(dense) + offset).astype(int).tolist()]
        cells = [c for k, c in enumerate(cells) if k == 0 or c != cells[k - 1]]
        if not self.is_open(cells[0]):
            return None
        path = [cells[0]]
        for cell in cells[1:]:
            if not self.is_open(cell):
                continue                            # inside a wall: judged on the open cell where it comes out
            last = path[-1]
            if cell == last:
                continue                            # back where it entered the wall
            di, dj = cell[0] - last[0], cell[1] - last[1]
            if max(abs(di), abs(dj)) > 1:
                return None                         # came out of the wall away from where it went in
            if di and dj:                           # diagonal step: go through an open corner cell
                corner = next((c for c in ((last[0] + di, last[1]), (last[0], last[1] + dj)) if self.is_open(c)), None)
                if corner is None:
                    return None                     # between two wall cells touching by a corner
                path.append(corner)
            path.append(cell)
        return path

    def classify(self, xy, routes, offset=CELL_OFFSET):
        path = self.cell_path(xy, offset)
        if path is None:
            return THROUGH_WALL
        word = self.word(path)
        return word if word in routes else OTHER

    def touches_wall(self, xy):
        cells = np.rint(np.asarray(xy)[:, :2] + CELL_OFFSET).astype(int)
        return bool(self.wall[cells[:, 0], cells[:, 1]].any())


def two_route_starts(maze, goal, tolerance):
    # {start: {word: length}} for every open cell with at least two routes to the goal
    starts = {}
    for cell in zip(*np.nonzero(~maze.wall)):
        cell = (int(cell[0]), int(cell[1]))
        if cell == goal:
            continue
        routes = maze.routes(cell, goal, tolerance)
        if len(routes) >= 2:
            starts[cell] = routes
    return starts


def route_names(routes):
    # short readable names: r1, r2, ... by length then word, with the side of each obstacle in the log
    return {word: "r{}".format(k + 1) for k, word in enumerate(sorted(routes, key=lambda w: (routes[w], w)))}


def describe(word):
    return " ".join("{}{}".format("+" if s > 0 else "-", o) for o, s in word) or "(no cut crossed)"


################################# rollouts ####################################
def diffuser_paths(figures, obs, target, n):
    # n plans from one start state, as plot_diffuser_plans.py
    cond = {0: obs, figures.diffusion.horizon - 1: np.array([*target, 0, 0])}
    return list(figures.sample_plans(cond, n)[:, :, :2])


def ppo_paths(env, agent, obs, n, stochastic):
    import torch
    from train import flatten_obs
    paths, goals = [], []
    for _ in range(n):
        env.reset()
        env.unwrapped.set_state(obs[:2].copy(), obs[2:].copy())     # same start state as the Diffuser plans
        o = env.unwrapped._get_obs()
        path, reached = [o[:2].copy()], False
        for _ in range(env.spec.max_episode_steps):
            state = torch.FloatTensor(flatten_obs(o, env))
            with torch.no_grad():
                if stochastic:
                    action = agent.policy_old.act(state)[0].numpy().flatten()
                else:
                    action = agent.policy_old.actor(state).numpy().flatten()
            action = np.clip(action, env.action_space.low, env.action_space.high)
            o, reward, done, _ = env.step(action)
            path.append(o[:2].copy())
            if reward > 0:
                reached = True
                break                               # route = path until its first step at the goal
            if done:
                break
        paths.append(np.array(path))
        goals.append(reached)
    return paths, goals


def load_ppo(env):
    from ppo import PPO
    from train import ROOT
    agent = PPO(env.observation_space.shape[0] + 2, env.action_space.shape[0], 3e-4, 1e-3, .995, 10, .2, True, PPO_STD)
    path = os.path.join(ROOT, "PPO_preTrained", env.spec.id, "PPO_{}_1_0.pth".format(env.spec.id))
    agent.load(path)
    return agent, path


################################## summary ####################################
def summarize(label, rows, tolerance, min_share):
    # statistics over the starts with at least two routes within `tolerance` steps of their shortest one; paths on
    # a longer candidate route count as "other" at this tolerance
    used, used_min, minority, totals = 0, 0, [], Counter()
    selected = [r for r in rows if sum(L <= r['lengths'][0] + tolerance for L in r['lengths']) >= 2]
    for row in selected:
        within = [k for k, L in enumerate(row['lengths']) if L <= row['lengths'][0] + tolerance]
        counts = sorted((row["r{}".format(k + 1)] for k in within), reverse=True)
        classified = sum(counts)
        used += counts[1] > 0
        used_min += classified > 0 and counts[1] >= min_share * classified
        minority.append(1 - counts[0] / classified if classified else np.nan)
        totals['classified'] += classified
        totals['samples'] += row['samples']
        for key in (THROUGH_WALL, NO_GOAL):
            totals[key] += row.get(key, 0)
    if not selected:
        print("{}, tolerance {} : no start".format(label, tolerance))
        return None
    n = len(selected)
    totals['other'] = totals['samples'] - totals['classified'] - totals[THROUGH_WALL] - totals[NO_GOAL]
    summary = dict(tolerance=tolerance, starts=n, two_used=used, two_used_min=used_min,
                   minority_mean=float(np.nanmean(minority)), minority_median=float(np.nanmedian(minority)),
                   samples=totals['samples'], through_wall=totals[THROUGH_WALL], other=totals['other'],
                   no_goal=totals[NO_GOAL])
    print("{}, tolerance {} : {} starts; at least two routes used: {} ({:.0%}); at least two routes with >= {:.0%} "
          "of the classified paths each: {} ({:.0%}); minority-route fraction (1 - share of the most used route, "
          "over classified paths): mean {:.3f}, median {:.3f}; through a wall {}, other {}, no goal {}, of {} paths".format(
              label, tolerance, n, used, used / n, min_share, used_min, used_min / n, summary['minority_mean'],
              summary['minority_median'], summary['through_wall'], summary['other'], summary['no_goal'],
              summary['samples']))
    return summary


def write_csv(path, rows, max_routes):
    header = ["start_x", "start_y", "n_routes", "route_lengths", "route_cuts", "samples"] + \
             ["route{}".format(k + 1) for k in range(max_routes)] + [THROUGH_WALL, OTHER]
    extra = [k for k in (NO_GOAL, "touching_wall", "greedy_route") if any(k in r for r in rows)]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header + extra)
        for r in rows:
            counts = [r["r{}".format(k + 1)] if k < r['n_routes'] else "" for k in range(max_routes)]
            writer.writerow([*r['start'], r['n_routes'], " ".join(map(str, r['lengths'])), r['cuts'], r['samples']] + counts +
                            [r[THROUGH_WALL], r[OTHER]] + [r.get(k, "") for k in extra])
    print("saved : " + path)


def figure(maze_env, figures, results, tolerance, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 5))
    for ax, (label, rows, names) in zip(np.atleast_1d(axes), results):
        figures.draw_maze(ax)
        for r in rows:
            counts = sorted((r[n] for n in names[r['start']].values()), reverse=True)
            classified = sum(counts)
            x, y = figures.to_axes(np.array(r['start'], dtype=float))
            if not classified:      # no plan / episode on a candidate route (PPO: never reached the goal)
                ax.scatter(x, y, s=260, c="lightgray", edgecolors="gray", zorder=20)
                ax.text(x, y, "x", ha="center", va="center", fontsize=7, color="gray", zorder=30)
                continue
            frac = 1 - counts[0] / classified
            ax.scatter(x, y, s=260, c=[frac], cmap="viridis", vmin=0, vmax=VMAX, edgecolors="black", zorder=20)
            ax.text(x, y, "{:.0f}".format(100 * frac), ha="center", va="center", fontsize=7,
                    color="white" if frac < .35 else "black", zorder=30)
        i, j = figures.to_axes(np.asarray(maze_env.unwrapped.get_target(), dtype=float))
        ax.scatter(i, j, marker="*", s=220, c="red", edgecolors="black", zorder=30)
        ax.set_title(label, fontsize=10)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, VMAX))
    fig.colorbar(sm, ax=axes, fraction=.03, label="minority-route fraction")
    fig.suptitle("Route use from the two-route starts (tolerance {} steps), {}\nnumber = minority-route % "
                 "(0 = always the same route); x = no path on a candidate route; star = goal".format(
                     tolerance, maze_env.spec.id), fontsize=11)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved : " + out)


################################### main ######################################
def main():
    parser = argparse.ArgumentParser(description="Count the routes of Diffuser plans and PPO paths from two-route starts")
    parser.add_argument("--env", default="maze2d-medium-v1")
    parser.add_argument("--logbase", default=None, help="folder of the Diffuser checkpoints (default: Diffuser_preTrained)")
    parser.add_argument("--epoch", default="latest", help="Diffuser checkpoint label, the N of state_N.pt")
    parser.add_argument("--samples", type=int, default=40, help="plans / PPO episodes per start")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tolerance", type=int, default=6,
                        help="extra cell steps allowed for a route (0 = equal length); summaries for 0, 2, ... up to it")
    parser.add_argument("--min_share", type=float, default=.1, help="minimum share of each of two routes")
    parser.add_argument("--ppo_std", type=float, default=PPO_STD, help="std of the stochastic PPO policy")
    parser.add_argument("--starts_only", action="store_true", help="list the two-route starts and stop (no model)")
    parser.add_argument("--no_diffuser", action="store_true")
    parser.add_argument("--no_ppo", action="store_true")
    parser.add_argument("--save_paths", default=None, help="npz file for the raw plans and PPO paths (not versioned)")
    parser.add_argument("--out", default=None, help="repo root for Diffuser_logs/, PPO_logs/ and figures/ (default: repo)")
    args = parser.parse_args()

    import gym
    import d4rl  # noqa: F401  registers the maze2d-* environments
    import torch

    env = gym.make(args.env)
    maze = MazeRoutes(env.unwrapped.maze_arr)
    goal = tuple(int(v) for v in np.rint(env.unwrapped.get_target()))
    starts = two_route_starts(maze, goal, args.tolerance)
    names = {s: route_names(routes) for s, routes in starts.items()}
    print("maze {} : goal {}, {} obstacle(s), cuts {}".format(args.env, goal, len(maze.obstacles), sorted(maze.cuts)))
    print("two-route starts (tolerance {} step(s)) : {}".format(args.tolerance, len(starts)))
    for s, routes in starts.items():
        print("  start {} : {}".format(s, "; ".join("{} = {} steps, cuts {}".format(names[s][w], routes[w], describe(w))
                                                   for w in sorted(routes, key=lambda w: names[s][w]))))
    if args.starts_only or not starts:
        return

    from test_diffuser import ROOT
    from plot_diffuser_plans import PlanFigures
    root = args.out or ROOT
    logbase = args.logbase or os.path.join(ROOT, "Diffuser_preTrained")
    figures = PlanFigures(args.env, logbase, args.epoch, args.seed, os.path.join(root, "figures"))
    print("diffuser checkpoint : state_{}.pt, saved at training step {}".format(figures.checkpoint, figures.train_step))
    figures.seed_all()

    # one start state per start cell, shared by both methods
    states = {}
    for s in starts:
        obs, target, _ = figures.start(s)
        states[s] = obs.copy()
    target = figures.env.unwrapped.get_target()

    max_routes = max(len(r) for r in starts.values())
    results, saved = [], {}

    def count(paths, s, reached=None, offset=CELL_OFFSET):
        row = dict(start=s, n_routes=len(starts[s]), samples=len(paths),
                   lengths=[starts[s][w] for w in sorted(starts[s], key=lambda w: names[s][w])],
                   cuts="; ".join(describe(w) for w in sorted(starts[s], key=lambda w: names[s][w])))
        row.update({n: 0 for n in names[s].values()})
        row.update({THROUGH_WALL: 0, OTHER: 0})
        if reached is not None:
            row[NO_GOAL] = 0
        for k, xy in enumerate(paths):
            if reached is not None and not reached[k]:
                row[NO_GOAL] += 1
                continue
            category = maze.classify(xy, starts[s], offset)
            row[names[s][category] if isinstance(category, tuple) else category] += 1
        return row

    if not args.no_diffuser:
        t0, rows, unshifted = time.time(), [], []
        torch.manual_seed(args.seed)
        for s in starts:
            plans = diffuser_paths(figures, states[s], target, args.samples)
            saved["diffuser_{}_{}".format(*s)] = np.array(plans, dtype=np.float32)
            row = count(plans, s)
            unshifted.append(count(plans, s, offset=0))
            row['touching_wall'] = sum(maze.touches_wall(p) for p in plans)
            rows.append(row)
            print("diffuser start {} : {}".format(s, {k: row[k] for k in list(names[s].values()) + [THROUGH_WALL, OTHER]}),
                  flush=True)
        print("diffuser : {:.0f} s".format(time.time() - t0))
        label = "Diffuser 2M, step {}, {} plans per start".format(figures.train_step, args.samples)
        for t in range(0, args.tolerance + 1, 2):
            summarize(label, rows, t, args.min_share)
        for t in range(0, args.tolerance + 1, 2):
            summarize(label + ", robustness: cells without the 0.2 shift", unshifted, t, args.min_share)
        write_csv(os.path.join(root, "Diffuser_logs", args.env, "routes_step{}_seed{}.csv".format(figures.train_step, args.seed)),
                  rows, max_routes)
        results.append(("Diffuser (step {}), {} plans/start".format(figures.train_step, args.samples), rows, names))

    if not args.no_ppo:
        t0, rows, unshifted = time.time(), [], []
        ppo_env = gym.make(args.env)
        ppo_env.reset(seed=args.seed)
        agent, path = load_ppo(ppo_env)
        agent.set_action_std(args.ppo_std)
        print("ppo weights : {}, action std {}".format(path, args.ppo_std))
        torch.manual_seed(args.seed)
        for s in starts:
            paths, reached = ppo_paths(ppo_env, agent, states[s], args.samples, stochastic=True)
            for k, (xy, ok) in enumerate(zip(paths, reached)):
                saved["ppo_{}_{}_{}_{}".format(*s, k, "goal" if ok else "nogoal")] = xy.astype(np.float32)
            row = count(paths, s, reached)
            unshifted.append(count(paths, s, reached, offset=0))
            greedy, greedy_reached = ppo_paths(ppo_env, agent, states[s], 1, stochastic=False)
            g = NO_GOAL if not greedy_reached[0] else maze.classify(greedy[0], starts[s])
            row['greedy_route'] = names[s][g] if isinstance(g, tuple) else g
            rows.append(row)
            print("ppo start {} : {}, greedy {}".format(
                s, {k: row[k] for k in list(names[s].values()) + [THROUGH_WALL, OTHER, NO_GOAL]}, row['greedy_route']),
                flush=True)
        print("ppo : {:.0f} s".format(time.time() - t0))
        label = "PPO stochastic (std {}), {} episodes per start".format(args.ppo_std, args.samples)
        for t in range(0, args.tolerance + 1, 2):
            summarize(label, rows, t, args.min_share)
        for t in range(0, args.tolerance + 1, 2):
            summarize(label + ", robustness: cells without the 0.2 shift", unshifted, t, args.min_share)
        greedy = Counter(r['greedy_route'] for r in rows)
        print("PPO greedy : one route per start by construction; routes {}".format(dict(greedy)))
        write_csv(os.path.join(root, "PPO_logs", args.env, "routes_PPO_1_0_std{}_seed{}.csv".format(args.ppo_std, args.seed)),
                  rows, max_routes)
        results.append(("PPO stochastic (std {}), {} episodes/start".format(args.ppo_std, args.samples), rows, names))

    if args.save_paths:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_paths)), exist_ok=True)
        np.savez_compressed(args.save_paths, **saved)
        print("saved : " + args.save_paths)
    if results:
        figure(env, figures, results, args.tolerance,
               os.path.join(root, "figures", "{}_routes_step{}_seed{}.png".format(args.env, figures.train_step, args.seed)))


if __name__ == '__main__':
    main()
