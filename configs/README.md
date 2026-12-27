# Configuration files

One YAML file per run; its seeds share the file. The training scripts take the seed on the command line (`--seed`),
set `training.seed` to it and add `_s<seed>` to `training.output_dir`, `training.log_dir` and `wandb.run_name`. The
first comment lines of each file say what the run is and give its command. The files were rewritten from the
configurations that were used: the same keys and values, comments removed, and the run names and W&B project names
written as in this repository. `run_names.csv` lists every run with its file, its options and the name under which it was trained.

## Files

| Folder | Files | Runs |
|---|---|---|
| `primary/method/` | `<task>_method` | The method, seeds 42, 43 and 44 per task (`pusht`, `blockpush`, `cube`, `libero`). Push-T seed 43 was also trained on the train/validation split of seed 42 (`--seed 43 --split-seed 42`). |
| `primary/fixed_budget/` | `fixed_budget_<task>_k<k>` | Fixed-budget runs of seed 42: one 100-epoch model per training budget k. LIBERO-Goal has no `k128` file because the LIBERO-Goal method run of seed 42 is that run. |
| `secondary/fixed_budget/` | `fixed_budget_<task>_k<k>` | The same runs with seeds 43 and 44. They switch the periodic rollouts off and save a checkpoint every 25 epochs. |
| `primary/cached_encoding/` | `cached_<task>` | The seed-42 method configuration trained with cached encoding (`scripts/training/train_cached.py`). |
| `secondary/ablation/` | `ablation_pusht_<arm>` | Push-T controls, one 100-epoch schedule, seeds 42, 43 and 44: `method`, `pool`, `random`, `teacher`, `dense`, `nodist`, `frozen`, `norm1`. |
| `secondary/ablation/` | `ablation_cube_<arm>` | Cube controls, 200 epochs: `method`, `pool`, `random`, `nodist`. |
| `secondary/ablation/` | `ablation_blockpush_<arm>` | BlockPush: `method` (retrained without periodic evaluations) and `pool`. |
| `secondary/ablation/` | `ablation_libero_pool` | LIBERO-Goal pooling-only control. |

Arms: `pool` = attention pooling over all 256 patches, no scorer and no gate; `random` / `teacher` = a fixed-size
patch subset chosen at random / by DINOv2's CLS-to-patch attention, no scorer and no gate; `dense` = every patch token
goes to the policy transformer; `nodist` = both distillation weights are 0; `frozen` = the scorer network is frozen after
the warm-up stage; `norm1` = the distillation target is DINOv2's own attention map (`scorer.teacher_norm1: true`).

## Keys

`data`

| Key | Meaning |
|---|---|
| `zarr_path` | Dataset written by `scripts/data/convert_*_to_zarr.py`. |
| `image_size`, `patch_size` | 224 and 14, i.e. 16 × 16 = 256 patches per image. |
| `obs_horizon`, `num_cameras`, `num_views` | Observation time steps, cameras, and their product, the number of observation images per sample. |
| `num_goal_views`, `fixed_goal_per_task` | LIBERO-Goal: number of goal images (one per camera) and one fixed goal per task. |
| `action_horizon`, `action_dim` | Length and dimension of the predicted action sequence. |
| `train_val_split` | Fraction of the episodes used for training. The split is drawn with `training.seed`, or with `data.split_seed` when it is set (`--split-seed`). |
| `augment`, `shift_pad` | Colour jitter on training images; `shift_pad` adds a random shift of up to that many pixels. |
| `subset_fraction`, `subset_num_episodes` | Use only part of the episodes. Every released file uses all of them. |
| `num_workers` | Data-loader workers. |

`scorer`

| Key | Meaning |
|---|---|
| `enabled` | `false` removes the scorer (controls `pool`, `random`, `teacher`, `dense`). |
| `hidden_dim` | Width of the scorer network. |
| `top_k` | Patch budget k. It sets the sparsity target ρ = k / 256 (`sparsity_target: auto`) and is the fixed top-k of the validation pass and of the rollouts when `adaptive_k` is false. |
| `adaptive_k`, `adaptive_k_temperature`, `adaptive_k_threshold`, `adaptive_k_min`, `adaptive_k_max` | The adaptive rule of the configuration: keep the smallest set of top-scoring patches that holds the fraction `threshold` of the softmax mass at temperature T, clipped to `[min, max]`. It is used by the validation pass and by the periodic rollouts of training. The reported evaluations set the rule at inference; see "Inference rule" in the main README. |
| `soft_mask`, `soft_mask_at_eval` | Training keeps every patch and weights it with the soft mask M = σ((s − b) / τ); in evaluation mode the hard rule is used unless `soft_mask_at_eval` is true. |
| `mask_temperature`, `mask_temperature_final`, `mask_temperature_anneal_frac` | τ at the start and at the end of the joint stage, and the fraction of that stage over which it is annealed linearly. |
| `mask_normalize` | Standardise the scores per image before the sigmoid. |
| `distill_weight`, `distill_weight_final` | λ_d during the warm-up and its value at the end of training. |
| `mask_distill_weight` | Weight of the second part of the distillation loss relative to λ_d (0.5). |
| `sparsity_weight`, `sparsity_target` | Weight of the budget term and its target; `auto` = `top_k` / 256. |
| `bimodality_weight`, `consistency_weight`, `score_l2_weight` | Weights of the bimodality term, of the temporal-consistency term (the masks of consecutive frames of one camera), and of an L2 penalty on the raw scores (0 in every released file). |
| `warmup_epochs`, `warmup_distill_only`, `warmup_strict` | Length of the warm-up stage; during it only the two distillation terms are optimised. |
| `use_global_context_token` | Push-T: the mean of all patch tokens is pooled as one extra token that is never masked. |
| `use_dino_attention_input` | `false`: the scorer reads the image only. |
| `teacher_norm1` | `true`: compute the distillation target with the first LayerNorm of the last DINOv2 block. Absent (false) in every run except `ablation_pusht_norm1`. |
| `freeze_after_warmup` | Control `frozen`. |
| `fixed_select`, `fixed_select_k` | Controls `random` and `teacher`, and their number of patches. |

`dinov2`: `model_name` is the timm name of the frozen encoder (`trainable: false`); `embed_dim` its token width.

`aggregation`: heads and dropout of the attention pooling.

`policy_transformer`: width, heads, layers, MLP ratio and dropout of the policy transformer. `goal_conditioning: false`
is set on the tasks without a goal image (Push-T, BlockPush, Cube); the LIBERO-Goal files omit the key and the goal
tokens are used. `dense_patches` is the control `dense`.

`diffusion`: number of training time steps, noise schedule, prediction target and number of denoising updates at
inference.

`training`

| Key | Meaning |
|---|---|
| `batch_size`, `num_epochs`, `lr`, `weight_decay`, `warmup_steps`, `grad_clip_norm` | Optimisation settings; `warmup_steps` is the learning-rate warm-up. |
| `grad_accum_steps` | Control `dense`: the batch is split into this many micro-batches per optimiser step, because it does not fit on a 24 GB card. |
| `skip_warmup_updates` | Controls without a scorer: nothing is trained during the warm-up epochs, while the learning-rate schedule and the weight average advance as in the method, so that the policy is trained on the same epochs. |
| `seed` | Training seed (`--seed` replaces it); it also draws the train/validation split and the layouts of the periodic rollouts. |
| `output_dir`, `log_dir`, `ckpt_every_epochs`, `log_every`, `device` | Checkpoint and log directories (without the seed, which the training script adds), and how often they are written. |

`wandb`: optional logging to Weights & Biases. Set `enabled: false` to train without an account (the control runs
already do).

`env_eval`: the periodic rollouts during training (the development evaluations that select `best_success_rate.pt`).

| Key | Meaning |
|---|---|
| `enabled` | `false` in the ablation runs and in the fixed-budget runs of seeds 43 and 44: they have no periodic rollouts, so no checkpoint is selected and the final checkpoint is the one that is evaluated. |
| `num_episodes`, `eval_every_epochs`, `skip_before_epoch` | Episodes per evaluation, the interval between evaluations, and the first epoch from which they run. |
| `num_final_evals` | Episodes of the evaluation after the last epoch. |
| `replan_every`, `max_episode_steps` | Actions executed before the policy is called again; episode length. |
| `goal_zarr_path`, `goal_episode_idx` | Push-T: every periodic episode starts from the initial state of this dataset episode. LIBERO-Goal: the dataset from which the goal images are read. |
| `seed`, `reward_task_id` | BlockPush and Cube: seed of the first periodic episode; Cube task variant. |
| `camera_name`, `robots`, `flip_images`, `randomize_init_state`, `async_cpu`, `cpu_threads_per_task` | LIBERO-Goal rollout settings. |
