# DINOv2-Guided Task-Aware Patch Selection for Attention Pooling in Visuomotor Diffusion Policies

Eko Nur Cahyo and Byoung Chul Ko (Department of Computer Engineering, Keimyung University, Daegu, Republic of Korea)

This repository contains the code for training and evaluating the policies of the paper on four simulated tasks:
Push-T, Block Pushing, Cube and LIBERO-Goal.

A frozen DINOv2 ViT-S/14 encodes each view into 256 patch tokens. A small convolutional scorer, initialised by
distillation from DINOv2's CLS-to-patch attention and trained jointly with the policy, scores the patches; at inference
the top-scoring patches are pooled into one token per view, and a block-causal transformer with a diffusion head
predicts the action chunk.

![Architecture](assets/architecture.png)

## Getting started

1. [Setup](#setup)
2. [Data](#data)
3. [Training](#training)
4. [Evaluation](#evaluation)

## Setup

Python 3.11 on Linux with an NVIDIA GPU. Cube needs other simulator versions than LIBERO, so there are two virtual
environments, at `.venv` and `.venv_cube` in the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
python3.11 -m venv .venv_cube
sed -n 's/^#cube //p' requirements.txt | .venv_cube/bin/pip install -r /dev/stdin --extra-index-url https://download.pytorch.org/whl/cu130
bash setup_third_party.sh
```

`setup_third_party.sh` fetches the Block Pushing and Cube environments of the reference Patch Policy code, LIBERO, and
mujoco 3.2.7 with robosuite 1.4.1 (`third_party_sim_ref/`). LIBERO-Goal training and rollouts must be started with
`PYTHONPATH=third_party_sim_ref`: the demonstrations were rendered with these simulator versions.

- LIBERO-Goal renders with OSMesa and Cube with EGL (packages `libosmesa6` and `libegl1`). On a machine with several
  GPUs, `MUJOCO_EGL_DEVICE_ID=<n>` selects the GPU that renders.
- The DINOv2 weights are downloaded by `timm` on first use.
- The method configurations log to Weights & Biases. Run `wandb login` first, or set `wandb.enabled: false`.

## Data

The demonstrations are those of the reference Patch Policy code, on the Hugging Face Hub
([gaoyuezhou/patch-policy-datasets](https://huggingface.co/datasets/gaoyuezhou/patch-policy-datasets)). Download and
unzip them into `dataset/patch_policy_datasets/`, then convert each task once:

```bash
.venv/bin/python scripts/data/convert_pusht_to_zarr.py     --raw_dir dataset/patch_policy_datasets/pusht_dataset      --out_dir dataset/pusht_dataset.zarr
.venv/bin/python scripts/data/convert_blockpush_to_zarr.py --raw_dir dataset/patch_policy_datasets/block_push_dataset --out_dir dataset/block_push_dataset.zarr
.venv/bin/python scripts/data/convert_cube_to_zarr.py      --raw_dir dataset/patch_policy_datasets/cube_dataset       --out_dir dataset/cube_dataset.zarr
.venv/bin/python scripts/data/convert_libero_to_zarr.py --src dataset/patch_policy_datasets/libero_dataset/libero_goal --out dataset/libero_goal_official_224.zarr
```

## Training

One configuration file per run; the seed is given on the command line (seeds 42, 43 and 44 in the paper):

```bash
.venv/bin/python -m src.training.train_pusht configs/primary/method/pusht_method.yaml --seed 42
.venv/bin/python -m src.training.train_blockpush configs/primary/method/blockpush_method.yaml --seed 42
.venv_cube/bin/python -m src.training.train_cube configs/primary/method/cube_method.yaml --seed 42
PYTHONPATH=third_party_sim_ref .venv/bin/python -m src.training.train_libero configs/primary/method/libero_method.yaml --seed 42
```

The seed-43 Push-T run of the main results was trained on the train/validation split of seed 42:
`--seed 43 --split-seed 42`. A run writes `checkpoints_<run>/` and `logs_<run>/` into the repository root, for example
`checkpoints_pusht_method_s43/`.

| Folder | Runs | Trained with |
|---|---|---|
| `configs/primary/method/` | The method | the commands above |
| `configs/primary/fixed_budget/` | Fixed patch budgets of 64, 128, 192 and 256, seed 42 | the commands above |
| `configs/secondary/fixed_budget/` | The same budgets, seeds 43 and 44 (no periodic rollouts) | `scripts/training/train_cached.py` |
| `configs/primary/cached_encoding/` | The method with the encoder outputs cached | `scripts/training/train_cached.py` |
| `configs/secondary/ablation/` | The controls, and the method retrained next to them | `scripts/training/train_cached.py` |

`scripts/training/train_cached.py` runs the same training code with the frozen encoder taken out of the optimisation
step:

```bash
.venv/bin/python scripts/training/train_cached.py train_pusht configs/secondary/ablation/ablation_pusht_pool.yaml --seed 42
```

Use `train_blockpush`, `train_cube` (with `.venv_cube/bin/python`) or `train_libero` (with the `PYTHONPATH`
prefix) for the other tasks. The first lines of every configuration file say what the run is and give its command;
`configs/README.md` describes the keys.

## Evaluation

Checkpoints are evaluated after training, on CPU. For example the selected Cube checkpoint of seed 42 on the held-out
episodes:

```bash
.venv/bin/python scripts/evaluation/eval_controls.py --task cube --checkpoint checkpoints_cube_method_s42/best_success_rate.pt \
    --rule adaptive --T 0.1 --k_min 8 --k_max 160 --env_seed_base 500000 --output_json results/cube_method_s42_heldout.json
```

`--task` is `pusht_random`, `pusht_fixed`, `cube`, `blockpush` or `libero`. The docstring of the script lists the
options of the controls (`--select random|teacher`, `--gate ones`, `--rule fixed --fixed_k K`, `--perturb kind:level`).
`scripts/evaluation/controls_jobs.py` writes one job per evaluation of the controls, the held-out test and the image
disturbances, and `scripts/evaluation/run_controls_queue.py` runs them. `scripts/evaluation/eval_selection_rule.py`
evaluates a checkpoint under a given selection rule (inference settings and fixed-budget runs).

Hard selection is applied only at inference, so the rule is set when a checkpoint is evaluated. The paper uses
T = 0.05 and k in [8, 128] on Push-T, and T = 0.1 and k in [8, 160] on the other three tasks. The rule stored in a
configuration (`scorer.adaptive_k*`, `scorer.top_k`) is the one of the validation pass and of the periodic rollouts
during training.

| Episodes | Push-T | BlockPush and Cube | LIBERO-Goal |
|---|---|---|---|
| Periodic rollouts during training | one fixed layout (`env_eval.goal_episode_idx`) | environment seed `env_eval.seed` (42) | layout seeds `training.seed` + 1000 × task |
| Development episodes | layout seeds 100000 + episode | 10 chunks of 10, seed 42 + 1000 × chunk | layout seeds 7 + 1000 × task |
| Held-out test episodes | layout seeds 200000 + episode | 10 chunks of 10, seed 500000 + 1000 × chunk | layout seeds 500 + 1000 × task |

## Notes

- The distillation target is the CLS-to-patch attention of the last DINOv2 block computed without the block's first
  LayerNorm (`get_cls_attention_to_patches` in `src/models/dinov2_encoder.py`); only `ablation_pusht_norm1` uses
  DINOv2's own map (`scorer.teacher_norm1: true`).
- The distillation loss has a second part with weight 0.5 (`scorer.mask_distill_weight`) on auxiliary per-patch logits
  (`scorer.mask_head`).
- On Push-T (`scorer.use_global_context_token: true`) the mean of all patch tokens is pooled as one extra token that is
  never masked.
- The periodic Push-T rollouts start every episode from one training layout for seeds 42 and 44; the held-out Push-T
  evaluations use random layouts (`--task pusht_random`).
- Cube frames are rendered on the GPU through EGL, and repeated evaluations of one Cube checkpoint with the same
  episodes differ by 0.03 to 0.11. The evaluation drivers seed torch and NumPy (`EVAL_TORCH_SEED`).
- The code is the code of the reported runs. For this release the comments were shortened; runs, files, folders,
  classes and W&B projects were renamed; the scripts were grouped into subfolders; and the configuration files of the
  seeds of a run were merged into one file (`--seed`). Checkpoints, datasets, result files and training logs are not
  included.

## Third-party code

See `THIRD_PARTY_NOTICES.md`. The comparison with Patch Policy in the paper quotes its published scores; no baseline
was re-run.

## Citation

The paper is under review. Until it is published, please cite this repository (`CITATION.cff`).
