# Third-party code: Diffuser

This folder holds **reused** code, not code written by the team.

- Repository: <https://github.com/jannerm/diffuser>
- Branch: `maze2d`
- Commit: `13b4d404bdbd9d0d74c08d5a51ee39f84e765830`
- License: MIT (Phil Wang; Michael Janner and Yilun Du), see [`LICENSE`](LICENSE)
- Paper: Janner, Du, Tenenbaum and Levine, *Planning with Diffusion for Flexible Behavior Synthesis*, ICML 2022

## Copied files

Copy of the commit above (`git archive`): the `diffuser/` package, `config/maze2d.py`,
`scripts/train.py`, `scripts/plan_maze2d.py` and `LICENSE`. The other files of the original repository
(Azure, notebook, Docker) are not included.

## Local changes

The commit `Vendor Diffuser maze2d branch` holds the untouched copy; `git diff` from that commit
on this folder shows exactly the following.

| File | Change | Reason |
|---|---|---|
| `diffuser/utils/arrays.py` | `DEVICE` picks the CPU without CUDA; `batch_to_device` uses it by default | the original code requires `cuda:0` |
| `diffuser/utils/training.py` | `render_samples` uses `DEVICE`; `load` loads the weights on `DEVICE` | same, and a model trained on GPU must load on CPU |
| `diffuser/guides/policies.py` | the conditions go to the model's device | same |
| `diffuser/utils/serialization.py` | `load_diffusion` replaces the device saved in the configs with `DEVICE` | a model trained on GPU must load on CPU |
| `config/maze2d.py` | `max_path_length: 4096` for `maze2d-umaze-v1` (40000 by default) | the 40000-step buffer exhausts 7 GB of RAM; umaze's longest segment is 3992 steps, so the training data does not change |
| `diffuser/utils/config.py` | `Config` subclasses `collections.abc.Mapping` instead of `collections.Mapping` | the alias was removed in Python 3.10 (the Alliance clusters' Python); works on 3.9 too |
| `diffuser/utils/training.py` | `save` also stores the optimizer state and writes through a temporary file renamed at the end; `load` restores the optimizer state when the checkpoint has one; new `resume` (load, check the label, continue at the next step); `train(until_step)` trains from the current step up to `until_step` instead of a number of steps | resume a training cut by a time limit or a node failure; a kill during a save keeps the previous checkpoint; checkpoints without optimizer state still load for evaluation |
| `scripts/train.py` | `--resume` flag: continues from the latest `state_*.pt` of the run folder, or exits at once if it is the run's last checkpoint; reseeds a resumed run with seed + step; the epoch loop starts at the resumed step's epoch and ends at the same total; prints the final step | same; with the same command, a chain of jobs continues one run |

`resume` refuses a checkpoint without optimizer state (saved before this change) and a checkpoint whose
label does not match its step for this run's `n_train_steps // n_saves`, i.e. a resume with another
`--steps` or `--saves` than the original run. The `step` key keeps its meaning (the last completed step,
whose label names the file), so the label-to-step mapping of the evaluation scripts is unchanged.

## Team code

`script/train_diffuser.py` runs `scripts/train.py` (and passes `--resume` on). `script/test_diffuser.py` reuses
the evaluation loop of `script/test.py` and takes from Diffuser the model loading (`load_diffusion`), `Policy`
and the controller of `scripts/plan_maze2d.py`.

## Differences from the original environment

Diffuser pins `gym==0.18.0`, `mujoco-py==2.0.2.13`, `torch==1.9.1` and Python 3.8. Here it runs in the
project's `mti881` environment (Python 3.9, `gym==0.23.1`, `mujoco-py` 2.1, `torch` 2.8 CPU), with
`einops`, `typed-argument-parser`, `gitpython` and `scikit-video` added. `environment-gpu.yml` only changes
`torch`. On the Alliance clusters (`cluster/`) it runs on Python 3.10 with `torch` 2.6.
