import os
import sys
import runpy
import argparse

import torch

# repo root (parent of script/): the vendored Diffuser code lives there, wherever the script is launched from
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIFFUSER_DIR = os.path.join(ROOT, "third_party", "diffuser")    # upstream code, see third_party/diffuser/UPSTREAM.md
sys.path.insert(0, DIFFUSER_DIR)

from diffuser.utils import set_seed


################################### Training ###################################
# Thin launcher around the upstream training loop (third_party/diffuser/scripts/train.py):
# every hyperparameter comes from third_party/diffuser/config/maze2d.py, this only sets the
# CPU device, the output folder and a shorter training than upstream's 2e6 steps.
# --resume is handled upstream (local change, see UPSTREAM.md): the latest state_*.pt of the run
# folder <logbase>/<env>/diffusion/H*_T* is restored with its optimizer state and step.
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a Diffuser model on D4RL Maze2D",
                                     epilog="other flags are passed to upstream, eg --batch_size 64")
    parser.add_argument("--env", default="maze2d-umaze-v1", help="maze2d-umaze-v1 / maze2d-medium-v1 / maze2d-large-v1")
    parser.add_argument("--steps", type=int, default=50000, help="training steps (upstream: 2000000)")
    parser.add_argument("--saves", type=int, default=10, help="number of checkpoints kept along the training")
    parser.add_argument("--seed", type=int, default=1, help="seed of the training")
    parser.add_argument("--logbase", default=os.path.join(ROOT, "Diffuser_preTrained"), help="folder of the checkpoints")
    parser.add_argument("--max_n_episodes", type=int, default=10000,
                        help="episode slots reserved for the dataset (upstream: 10000; large needs 1100 on 8 GB of RAM)")
    parser.add_argument("--resume", action="store_true",
                        help="continue the run from its latest checkpoint in --logbase (same --env, --steps and --saves); "
                             "starts at step 0 when there is none, exits when the run is already complete")
    args, extras = parser.parse_known_args()

    set_seed(args.seed)

    # upstream reserves max_n_episodes x max_path_length rows per field; not a config flag, so set its default here
    import diffuser.datasets.sequence as sequence
    init = sequence.SequenceDataset.__init__
    init.__defaults__ = tuple(args.max_n_episodes if d == 10000 else d for d in init.__defaults__)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device : " + device)

    # upstream reads its flags from the command line; sample_freq 0 skips the slow sample renders on CPU
    sys.argv = [os.path.join(DIFFUSER_DIR, "scripts", "train.py"),
                "--config", "config.maze2d",
                "--dataset", args.env,
                "--device", device,
                "--logbase", args.logbase,
                "--n_train_steps", str(args.steps),
                "--n_saves", str(args.saves),
                "--n_steps_per_epoch", str(min(10000, args.steps)),
                "--sample_freq", "0"] + (["--resume"] if args.resume else []) + extras

    runpy.run_path(sys.argv[0], run_name="__main__")

    if device == "cuda":
        print("gpu memory : peak {:.2f} GB of {:.2f} GB".format(
            torch.cuda.max_memory_reserved() / 1e9, torch.cuda.get_device_properties(0).total_memory / 1e9))
