import os
import sys
import torch
import diffuser.utils as utils
import pdb


#-----------------------------------------------------------------------------#
#----------------------------------- setup -----------------------------------#
#-----------------------------------------------------------------------------#

class Parser(utils.Parser):
    dataset: str = 'maze2d-large-v1'
    config: str = 'config.maze2d'
    resume: bool = False    # continue from the latest state_*.pt in savepath

args = Parser().parse_args('diffusion')

n_epochs = int(args.n_train_steps // args.n_steps_per_epoch)
total_steps = n_epochs * args.n_steps_per_epoch

## --resume: the latest checkpoint of this run, if any; stop here when it is already
## the last checkpoint of the run (steps after the last save are never saved)
resume_epoch = utils.get_latest_epoch((args.savepath,)) if args.resume else -1
if resume_epoch >= 0:
    saved_step = torch.load(os.path.join(args.savepath, f'state_{resume_epoch}.pt'), map_location='cpu')['step']
    last_save_step = (total_steps - 1) // args.save_freq * args.save_freq
    if saved_step >= last_save_step:
        print(f'[ scripts/train ] Training already complete: state_{resume_epoch}.pt holds step {saved_step}, '
              f'the last checkpoint of a {total_steps}-step run')
        sys.exit(0)
elif args.resume:
    print(f'[ scripts/train ] No checkpoint in {args.savepath}: starting from step 0')


#-----------------------------------------------------------------------------#
#---------------------------------- dataset ----------------------------------#
#-----------------------------------------------------------------------------#

dataset_config = utils.Config(
    args.loader,
    savepath=(args.savepath, 'dataset_config.pkl'),
    env=args.dataset,
    horizon=args.horizon,
    normalizer=args.normalizer,
    preprocess_fns=args.preprocess_fns,
    use_padding=args.use_padding,
    max_path_length=args.max_path_length,
)

render_config = utils.Config(
    args.renderer,
    savepath=(args.savepath, 'render_config.pkl'),
    env=args.dataset,
)

dataset = dataset_config()
renderer = render_config()

observation_dim = dataset.observation_dim
action_dim = dataset.action_dim


#-----------------------------------------------------------------------------#
#------------------------------ model & trainer ------------------------------#
#-----------------------------------------------------------------------------#

model_config = utils.Config(
    args.model,
    savepath=(args.savepath, 'model_config.pkl'),
    horizon=args.horizon,
    transition_dim=observation_dim + action_dim,
    cond_dim=observation_dim,
    dim_mults=args.dim_mults,
    device=args.device,
)

diffusion_config = utils.Config(
    args.diffusion,
    savepath=(args.savepath, 'diffusion_config.pkl'),
    horizon=args.horizon,
    observation_dim=observation_dim,
    action_dim=action_dim,
    n_timesteps=args.n_diffusion_steps,
    loss_type=args.loss_type,
    clip_denoised=args.clip_denoised,
    predict_epsilon=args.predict_epsilon,
    ## loss weighting
    action_weight=args.action_weight,
    loss_weights=args.loss_weights,
    loss_discount=args.loss_discount,
    device=args.device,
)

trainer_config = utils.Config(
    utils.Trainer,
    savepath=(args.savepath, 'trainer_config.pkl'),
    train_batch_size=args.batch_size,
    train_lr=args.learning_rate,
    gradient_accumulate_every=args.gradient_accumulate_every,
    ema_decay=args.ema_decay,
    sample_freq=args.sample_freq,
    save_freq=args.save_freq,
    label_freq=int(args.n_train_steps // args.n_saves),
    save_parallel=args.save_parallel,
    results_folder=args.savepath,
    bucket=args.bucket,
    n_reference=args.n_reference,
    n_samples=args.n_samples,
)

#-----------------------------------------------------------------------------#
#-------------------------------- instantiate --------------------------------#
#-----------------------------------------------------------------------------#

model = model_config()

diffusion = diffusion_config(model)

trainer = trainer_config(diffusion, dataset, renderer)

if resume_epoch >= 0:
    trainer.resume(resume_epoch)
    ## new random stream per chunk, so a resumed run does not replay the first batches and noise
    utils.set_seed((torch.initial_seed() + trainer.step) % 2**32)


#-----------------------------------------------------------------------------#
#------------------------ test forward & backward pass -----------------------#
#-----------------------------------------------------------------------------#

utils.report_parameters(model)

print('Testing forward...', end=' ', flush=True)
batch = utils.batchify(dataset[0])
loss, _ = diffusion.loss(*batch)
loss.backward()
print('✓')


#-----------------------------------------------------------------------------#
#--------------------------------- main loop ---------------------------------#
#-----------------------------------------------------------------------------#

## epoch i trains steps [i * n_steps_per_epoch, (i + 1) * n_steps_per_epoch); a resumed
## trainer starts inside its epoch and runs to the same total
for i in range(trainer.step // args.n_steps_per_epoch, n_epochs):
    print(f'Epoch {i} / {n_epochs} | {args.savepath}')
    trainer.train(until_step=(i + 1) * args.n_steps_per_epoch)

print(f'[ scripts/train ] Training complete: {trainer.step} of {total_steps} steps | {args.savepath}')
