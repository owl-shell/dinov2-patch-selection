import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.libero_dataset import LiberoGoalZarrDataset, collate_fn
from src.models.patch_selection import PatchSelection
from src.training.losses import diffusion_bc_loss
from src.utils.config import apply_seed, load_config
from src.utils.deploy import save_release_checkpoint
from src.utils.ema import EMAModel
from src.utils.visualization import visualize_patch_selection

try:
    from src.inference.libero_env_wrapper import LiberoRolloutEnv
    from scripts.evaluation.evaluate_libero_success_rate import run_episode, load_goal_image, load_init_state
    from src.inference.policy_wrapper import PatchSelectionInference
    from src.utils.libero_tasks import BDDL_DIR, DEMOS_PER_TASK, TASKS
    _ENV_EVAL_AVAILABLE = True
except Exception:
    _ENV_EVAL_AVAILABLE = False


def build_optimizer(model, cfg):
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )


def build_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 1.0):

    import math

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine
    return lr_lambda


@torch.no_grad()
def run_validation(model, val_loader, device):
    model.eval()
    total_loss, total_bc, total_mask_distill, total_score_distill, total_mask, total_k, n = \
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        _, loss_dict = diffusion_bc_loss(model, batch)
        bsz = batch["obs_image"].shape[0]
        total_loss += loss_dict["total"].item() * bsz
        total_bc += loss_dict["bc_loss"].item() * bsz
        total_mask_distill += loss_dict["mask_distill_loss"].item() * bsz
        total_score_distill += loss_dict["score_distill_loss"].item() * bsz
        total_k += loss_dict["avg_k_used"].item() * bsz
        n += bsz
    model.train()
    return {
        "total": total_loss / max(1, n),
        "bc_loss": total_bc / max(1, n),
        "mask_distill_loss": total_mask_distill / max(1, n),
        "score_distill_loss": total_score_distill / max(1, n),
        "avg_k_used": total_k / max(1, n),
    }


def init_wandb(cfg):

    wandb_cfg = getattr(cfg, "wandb", None)
    if wandb_cfg is None or not getattr(wandb_cfg, "enabled", False):
        return None
    if not _WANDB_AVAILABLE:
        print("[warn] wandb.enabled=true in config but the `wandb` package isn't "
              "installed - run `pip install wandb`. Continuing without W&B.")
        return None
    try:
        run = wandb.init(
            project=wandb_cfg.project,
            entity=getattr(wandb_cfg, "entity", None),
            name=getattr(wandb_cfg, "run_name", None),
            config=dict(cfg),
        )
        print(f"[setup] W&B run started: {run.url}")
        return run
    except Exception as e:
        print(f"[warn] wandb.init() failed ({e}) - continuing without W&B. "
              f"Run `wandb login` on this machine first, or set WANDB_API_KEY.")
        return None


@torch.no_grad()
def run_env_eval(model, cfg, action_min, action_max, device, num_episodes=None):
    env_cfg = cfg.env_eval
    if num_episodes is None:
        num_episodes = env_cfg.num_episodes
    num_tasks = len(TASKS)
    assert num_episodes % num_tasks == 0, (
        f"env_eval num_episodes={num_episodes} must be a multiple of {num_tasks} "
        f"(number of LIBERO-goal tasks) so it splits evenly per task."
    )
    episodes_per_task = num_episodes // num_tasks

    was_training = model.training
    model.eval()

    policy = PatchSelectionInference.from_live_model(model, cfg, action_min, action_max, device)
    obs_horizon = getattr(cfg.data, "obs_horizon", 1)
    num_cameras = getattr(cfg.data, "num_cameras", 1)
    camera_names = ["agentview", "robot0_eye_in_hand"][:num_cameras]

    per_task_rates = {}
    for task_idx, task_name in enumerate(TASKS):
        bddl_file = os.path.join(BDDL_DIR, f"{task_name}.bddl")
        ep_offset = task_idx * DEMOS_PER_TASK
        goal_eval_args = argparse.Namespace(
            goal_image_path=None, goal_zarr_path=env_cfg.goal_zarr_path,
            goal_episode_idx=ep_offset,
            num_goal_views=getattr(cfg.data, "num_goal_views", 1),
        )
        goal_image = load_goal_image(goal_eval_args)
        init_state = load_init_state(goal_eval_args)
        env = LiberoRolloutEnv(
            bddl_file=bddl_file, robots=env_cfg.robots, camera_names=camera_names,
            image_size=cfg.data.image_size, max_episode_steps=env_cfg.max_episode_steps,
            init_state=init_state,
            randomize_init_state=getattr(env_cfg, "randomize_init_state", False),
            flip_vertical=getattr(env_cfg, "flip_images", False),
            seed=int(cfg.training.seed) + task_idx * 1000,
            action_dim=cfg.data.action_dim,
        )
        successes = []
        for _ in range(episodes_per_task):
            success = run_episode(policy, env, goal_image, env_cfg.replan_every, obs_horizon=obs_horizon)
            successes.append(success)
        env.close()
        per_task_rates[task_name] = sum(successes) / max(1, len(successes))

    print("[env eval] per-task success rate: " +
          ", ".join(f"{k}={v:.0%}" for k, v in per_task_rates.items()))
    successes = list(per_task_rates.values())  # one averaged rate per task, not per episode

    if was_training:
        model.train()
    return float(sum(successes) / max(1, len(successes)))


def launch_cpu_eval(ckpt_path: str, out_dir: str, num_episodes: int, randomize: bool,
                    threads: int) -> subprocess.Popen:
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    script = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "evaluation", "eval_libero_cpu.py")
    log = open(os.path.join(out_dir, "eval.out"), "w")
    return subprocess.Popen(
        [sys.executable, os.path.abspath(script), "main", os.path.abspath(ckpt_path),
         str(num_episodes // 10), str(int(randomize)), os.path.abspath(out_dir), str(threads)],
        stdout=log, stderr=subprocess.STDOUT, env=env)


def read_cpu_eval(out_dir: str):
    """success_rate from a finished eval's summary.json, None if it failed"""
    path = os.path.join(out_dir, "summary.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        summary = json.load(f)
    if summary.get("episodes", 0) == 0:
        return None
    return summary


def main(config_path: str, seed=None):
    cfg = apply_seed(load_config(config_path), seed)

    torch.manual_seed(cfg.training.seed)
    device = torch.device(
        cfg.training.device if torch.cuda.is_available() and cfg.training.device == "cuda" else "cpu"
    )
    if device.type == "cpu" and cfg.training.device == "cuda":
        print("[warn] CUDA requested but not available - falling back to CPU.")

    os.makedirs(cfg.training.output_dir, exist_ok=True)
    os.makedirs(cfg.training.log_dir, exist_ok=True)

    subset_fraction = getattr(cfg.data, "subset_fraction", 1.0)
    subset_num_episodes = getattr(cfg.data, "subset_num_episodes", None)
    subset_first_n_per_task = getattr(cfg.data, "subset_first_n_per_task", None)
    if (subset_num_episodes is not None or subset_fraction < 1.0
            or subset_first_n_per_task is not None):
        print(f"[setup] SUBSET MODE - subset_fraction={subset_fraction} "
              f"subset_num_episodes={subset_num_episodes} "
              f"subset_first_n_per_task={subset_first_n_per_task}")

    print(f"[setup] loading dataset from {cfg.data.zarr_path}")
    obs_horizon = getattr(cfg.data, "obs_horizon", 1)
    num_cameras = getattr(cfg.data, "num_cameras", 1)
    if obs_horizon > 1 or num_cameras > 1:
        num_views = getattr(cfg.data, "num_views", 1)
        expected = obs_horizon * num_cameras
        assert num_views == expected, (
            f"data.obs_horizon={obs_horizon} x data.num_cameras={num_cameras} stack into the "
            f"obs token dimension PatchSelection reads as data.num_views (see LiberoGoalZarrDataset's "
            f"docstring) - they must match, got num_views={num_views}, expected {expected}."
        )
    fixed_goal_per_task = getattr(cfg.data, "fixed_goal_per_task", False)
    num_goal_views = getattr(cfg.data, "num_goal_views", 1)
    train_ds = LiberoGoalZarrDataset(
        zarr_path=cfg.data.zarr_path, image_size=cfg.data.image_size,
        action_horizon=cfg.data.action_horizon, action_dim=cfg.data.action_dim,
        split="train", train_val_split=cfg.data.train_val_split, seed=cfg.training.seed,
        subset_fraction=subset_fraction, subset_num_episodes=subset_num_episodes,
        subset_first_n_per_task=subset_first_n_per_task,
        obs_horizon=obs_horizon, augment=getattr(cfg.data, "augment", False),
        shift_pad=int(getattr(cfg.data, "shift_pad", 0) or 0),   # train split only
        fixed_goal_per_task=fixed_goal_per_task, num_goal_views=num_goal_views,
    )
    val_ds = LiberoGoalZarrDataset(
        zarr_path=cfg.data.zarr_path, image_size=cfg.data.image_size,
        action_horizon=cfg.data.action_horizon, action_dim=cfg.data.action_dim,
        split="val", train_val_split=cfg.data.train_val_split, seed=cfg.training.seed,
        subset_fraction=subset_fraction, subset_num_episodes=subset_num_episodes,
        subset_first_n_per_task=subset_first_n_per_task,
        obs_horizon=obs_horizon, fixed_goal_per_task=fixed_goal_per_task,
        num_goal_views=num_goal_views,
    )
    print(f"[setup] train steps={len(train_ds)}  val steps={len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.training.batch_size, shuffle=True,
        num_workers=cfg.data.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"), drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.training.batch_size, shuffle=False,
        num_workers=cfg.data.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    print("[setup] building model")
    model = PatchSelection(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[setup] trainable params: {n_params / 1e6:.2f}M "
          f"(DINOv2 trainable={cfg.dinov2.trainable})")

    ema = EMAModel(model, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999,
                    update_after_step=0)

    optimizer = build_optimizer(model, cfg)
    total_steps = len(train_loader) * cfg.training.num_epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(cfg.training.warmup_steps, total_steps)
    )

    writer = SummaryWriter(log_dir=cfg.training.log_dir)
    wandb_run = init_wandb(cfg)

    # CSV metrics log next to TensorBoard
    metrics_csv_path = os.path.join(cfg.training.log_dir, "metrics.csv")
    with open(metrics_csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", 
                                "train_loss", 
                                "train_bc_loss", 
                                "train_mask_distill_loss",
                                "train_score_distill_loss", 
                                "val_loss", 
                                "val_bc_loss", 
                                "val_mask_distill_loss",
                                "val_score_distill_loss", 
                                "val_avg_k_used"])

    reward_history_csv_path = os.path.join(cfg.training.log_dir, "reward_history.csv")
    with open(reward_history_csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "success_rate"])

    global_step = 0
    best_val_loss = float("inf")
    reward_history = []
    best_success_rate = float("-inf")
    pending_evals = []
    env_eval_cfg = getattr(cfg, "env_eval", None)
    env_eval_enabled = env_eval_cfg is not None and getattr(env_eval_cfg, "enabled", False)
    if env_eval_enabled and not _ENV_EVAL_AVAILABLE:
        print("[warn] env_eval.enabled=true but the simulator stack isn't importable "
              "(robosuite/mujoco/bddl/libero); see Environments in the README. "
              "Continuing WITHOUT environment rollout evaluation.")
        env_eval_enabled = False
    if env_eval_enabled:
        import mujoco, robosuite
        if (os.environ.get("LIBERO_ALLOW_OLD_SIM") != "1"
                and (mujoco.__version__ != "3.2.7" or robosuite.__version__ != "1.4.1")):
            raise RuntimeError(
                f"LIBERO env_eval needs mujoco 3.2.7 / robosuite 1.4.1, got "
                f"{mujoco.__version__} / {robosuite.__version__}. "
                f"Launch with PYTHONPATH=third_party_sim_ref.")

    warmup_epochs = int(getattr(cfg.scorer, "warmup_epochs", 0))
    for epoch in range(cfg.training.num_epochs):
        model.train()
        model.set_epoch(epoch, cfg.training.num_epochs)
        # same schedule for the EMA copy, which is the one evaluated and saved
        if "ema" in dir() and hasattr(ema, "averaged_model"):
            ema.averaged_model.set_epoch(epoch, cfg.training.num_epochs)
        if warmup_epochs > 0 and epoch == warmup_epochs:
            print(f"[train] stage 1 (distill-only warm-up) finished after "
                  f"{warmup_epochs} epochs -> joint scorer+diffusion training")
        epoch_start = time.time()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}", dynamic_ncols=True)
        epoch_loss_sum, epoch_bc_sum, epoch_mask_distill_sum, epoch_score_distill_sum, epoch_mask_sum, epoch_loss_count = \
            0.0, 0.0, 0.0, 0.0, 0.0, 0

        skip_stage1 = bool(getattr(cfg.training, "skip_warmup_updates", False)) and model.in_warmup
        if skip_stage1:
            for _ in range(len(train_loader)):
                scheduler.step()
                ema.step(model)
                global_step += 1
            print(f"[train] epoch {epoch}: stage-1 updates skipped (training.skip_warmup_updates)")

        for batch in ([] if skip_stage1 else pbar):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            loss, loss_dict = diffusion_bc_loss(model, batch)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            ema.step(model)

            bsz = batch["obs_image"].shape[0]
            epoch_loss_sum += loss_dict["total"].item() * bsz
            epoch_bc_sum += loss_dict["bc_loss"].item() * bsz
            epoch_mask_distill_sum += loss_dict["mask_distill_loss"].item() * bsz
            epoch_score_distill_sum += loss_dict["score_distill_loss"].item() * bsz
            epoch_loss_count += bsz

            if global_step % cfg.training.log_every == 0:
                lr = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{loss.item():.4f}", bc=f"{loss_dict['bc_loss'].item():.4f}",
                                  mdist=f"{loss_dict['mask_distill_loss'].item():.4f}",
                                  sdist=f"{loss_dict['score_distill_loss'].item():.4f}",
                                  k=f"{loss_dict['avg_k_used'].item():.0f}", lr=f"{lr:.2e}")
                writer.add_scalar("train/avg_k_used", loss_dict["avg_k_used"].item(), global_step)
                writer.add_scalar("train/loss", loss_dict["total"].item(), global_step)
                writer.add_scalar("train/bc_loss", loss_dict["bc_loss"].item(), global_step)
                writer.add_scalar("train/mask_distill_loss", loss_dict["mask_distill_loss"].item(), global_step)
                writer.add_scalar("train/score_distill_loss", loss_dict["score_distill_loss"].item(), global_step)
                for _k in ("sparsity_loss", "consistency_loss", "mask_mean",
                           "mask_frac_mid", "tau", "lambda_distill", "score_std",
                           "mask_mean_at_tau_final", "mask_frac_mid_at_tau_final",
                           "bimodality_loss", "mask_bias"):
                    if _k in loss_dict:
                        writer.add_scalar(f"train/{_k}", loss_dict[_k].item(), global_step)
                writer.add_scalar("train/lr", lr, global_step)
                if wandb_run is not None:
                    wandb.log({
                        "train/loss": loss_dict["total"].item(),
                        "train/bc_loss": loss_dict["bc_loss"].item(),
                        "train/mask_distill_loss": loss_dict["mask_distill_loss"].item(),
                        "train/score_distill_loss": loss_dict["score_distill_loss"].item(),
                        "train/avg_k_used": loss_dict["avg_k_used"].item(),
                        **{f"train/{_k}": loss_dict[_k].item()
                           for _k in ("sparsity_loss", "consistency_loss", "mask_mean",
                                      "mask_frac_mid", "tau", "lambda_distill", "score_std",
                                      "mask_mean_at_tau_final", "mask_frac_mid_at_tau_final",
                                      "bimodality_loss", "mask_bias")
                           if _k in loss_dict},
                        "train/lr": lr,
                    }, step=global_step)

            global_step += 1

        val_metrics = run_validation(model, val_loader, device)
        val_loss = val_metrics["total"]
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/bc_loss", val_metrics["bc_loss"], epoch)
        writer.add_scalar("val/mask_distill_loss", val_metrics["mask_distill_loss"], epoch)
        writer.add_scalar("val/score_distill_loss", val_metrics["score_distill_loss"], epoch)
        writer.add_scalar("val/avg_k_used", val_metrics["avg_k_used"], epoch)
        
        epoch_time = time.time() - epoch_start
        train_loss_avg = epoch_loss_sum / max(1, epoch_loss_count)
        train_bc_avg = epoch_bc_sum / max(1, epoch_loss_count)
        train_mask_distill_avg = epoch_mask_distill_sum / max(1, epoch_loss_count)
        train_score_distill_avg = epoch_score_distill_sum / max(1, epoch_loss_count)
        train_mask_avg = epoch_mask_sum / max(1, epoch_loss_count)
        print(f"[epoch {epoch}] val_loss={val_loss:.4f} (bc={val_metrics['bc_loss']:.4f}, "
              f"mask_distill={val_metrics['mask_distill_loss']:.4f}, "
              f"score_distill={val_metrics['score_distill_loss']:.4f}, "
              f"avg_k_used={val_metrics['avg_k_used']:.1f})  time={epoch_time:.1f}s")

        with open(metrics_csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss_avg, train_bc_avg, train_mask_distill_avg,
                                     train_score_distill_avg,
                                     val_loss,
                                     val_metrics["bc_loss"], 
                                     val_metrics["mask_distill_loss"],
                                     val_metrics["score_distill_loss"], 
                                     val_metrics["avg_k_used"]])

        if wandb_run is not None:
            wandb.log(
                {"val/loss": val_loss, "val/bc_loss": val_metrics["bc_loss"],
                 "val/mask_distill_loss": val_metrics["mask_distill_loss"],
                 "val/score_distill_loss": val_metrics["score_distill_loss"],
                 "val/avg_k_used": val_metrics["avg_k_used"],
                 "train/epoch_loss": train_loss_avg,
                 "epoch": epoch, 
                 "epoch_time_sec": epoch_time},
                step=global_step,
            )
            log_every_n_epochs = getattr(cfg.wandb, "log_images_every_epochs", 0)
            num_log_images = getattr(cfg.wandb, "num_log_images", 2)
            if log_every_n_epochs > 0 and (epoch % log_every_n_epochs == 0):
                try:
                    n_imgs = min(num_log_images, len(val_ds))
                    for i in range(n_imgs):
                        item = val_ds[i]
                        vis_image = item["obs_image"]
                        if vis_image.dim() == 4:  # obs_horizon > 1: show only the latest frame
                            vis_image = vis_image[-1]
                        fig = visualize_patch_selection(
                            model, cfg, vis_image, device,
                            sample_title=f"epoch {epoch}, val sample #{i}",
                            return_fig=True,
                        )
                        wandb.log({f"patch_selection/sample_{i}": wandb.Image(fig)}, step=global_step)
                        import matplotlib.pyplot as plt
                        plt.close(fig)
                except Exception as e:
                    print(f"[warn] failed to log patch-selection images to W&B this epoch: {e}")

        _eval_skip_before = int(getattr(env_eval_cfg, "skip_before_epoch", 0))
        if env_eval_enabled and epoch < _eval_skip_before and ((epoch + 1) % env_eval_cfg.eval_every_epochs == 0):
            print(f"[epoch {epoch}] env rollout eval SKIPPED "
                  f"(env_eval.skip_before_epoch={_eval_skip_before}; tau still annealing, "
                  f"so a rollout number here would not be comparable to the later ones)")
        def _record_eval(ep, summary, ckpt_path):
            rate = summary["success_rate"]
            reward_history.append(rate)
            print(f"[epoch {ep}] env rollout success_rate={rate:.1%} "
                  f"(async CPU eval, {summary['successes']}/{summary['episodes']}, "
                  f"wrong_task={summary['wrong_task']} nothing={summary['nothing']}, "
                  f"{summary['minutes']:.0f} min; best so far: {max(reward_history):.1%})")
            with open(reward_history_csv_path, "a", newline="") as f:
                csv.writer(f).writerow([ep, rate])
            if wandb_run is not None:
                wandb.log({"eval/success_rate": rate, "eval/epoch": ep if isinstance(ep, int) else cfg.training.num_epochs,
                           "eval/wrong_task": summary["wrong_task"], "eval/nothing": summary["nothing"]},
                          step=global_step)
            return rate

        if env_eval_enabled and getattr(env_eval_cfg, "async_cpu", False):
            still = []
            for ep_, proc_, dir_, ck_ in pending_evals:
                if proc_.poll() is None:
                    still.append((ep_, proc_, dir_, ck_))
                    continue
                summary = read_cpu_eval(dir_)
                if summary is None:
                    print(f"[warn] async CPU eval of epoch {ep_} failed (rc={proc_.returncode}), see {dir_}/eval.out")
                    continue
                rate = _record_eval(ep_, summary, ck_)
                if rate > best_success_rate:
                    best_success_rate = rate
                    shutil.copyfile(ck_, os.path.join(cfg.training.output_dir, "best_success_rate.pt"))
                    print(f"[epoch {ep_}] new best success-rate checkpoint saved (success_rate={rate:.1%})")
            pending_evals = still

        if (env_eval_enabled and getattr(env_eval_cfg, "async_cpu", False)
                and epoch >= _eval_skip_before and ((epoch + 1) % env_eval_cfg.eval_every_epochs == 0)):
            ck = os.path.join(cfg.training.output_dir, f"eval_epoch_{epoch}.pt")
            torch.save({"model": ema.averaged_model.state_dict(), "cfg": dict(cfg), "epoch": epoch,
                        "val_loss": val_loss,
                        "action_min": train_ds.action_min, "action_max": train_ds.action_max}, ck)
            d = os.path.join(cfg.training.log_dir, f"eval_epoch_{epoch}")
            pending_evals.append((epoch, launch_cpu_eval(
                ck, d, env_eval_cfg.num_episodes, getattr(env_eval_cfg, "randomize_init_state", True),
                int(getattr(env_eval_cfg, "cpu_threads_per_task", 6))), d, ck))
            print(f"[epoch {epoch}] async CPU eval launched -> {d}")
        elif env_eval_enabled and epoch >= _eval_skip_before and ((epoch + 1) % env_eval_cfg.eval_every_epochs == 0):
            try:
                success_rate = run_env_eval(
                    ema.averaged_model, cfg, train_ds.action_min, train_ds.action_max, device
                )
                reward_history.append(success_rate)
                print(f"[epoch {epoch}] env rollout success_rate={success_rate:.1%} "
                      f"(best so far: {max(reward_history):.1%})")

                with open(reward_history_csv_path, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, success_rate])

                if wandb_run is not None:
                    wandb.log({"eval/success_rate": success_rate}, step=global_step)

                if success_rate > best_success_rate:
                    best_success_rate = success_rate
                    torch.save(
                        {"model": ema.averaged_model.state_dict(), "cfg": dict(cfg), "epoch": epoch,
                         "val_loss": val_loss, "success_rate": success_rate,
                         "action_min": train_ds.action_min, "action_max": train_ds.action_max},
                        os.path.join(cfg.training.output_dir, "best_success_rate.pt"),
                    )
                    print(f"[epoch {epoch}] new best success-rate checkpoint saved "
                          f"(success_rate={success_rate:.1%})")
            except Exception as e:
                print(f"[warn] environment rollout evaluation failed this epoch, "
                      f"skipping (training continues): {e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model": ema.averaged_model.state_dict(), "cfg": dict(cfg), "epoch": epoch,
                 "val_loss": val_loss,
                 "action_min": train_ds.action_min, "action_max": train_ds.action_max},
                os.path.join(cfg.training.output_dir, "best.pt"),
            )
            print(f"[epoch {epoch}] new best checkpoint saved (val_loss={val_loss:.4f})")

        if (epoch + 1) % cfg.training.ckpt_every_epochs == 0:
            torch.save(
                {"model": ema.averaged_model.state_dict(), "cfg": dict(cfg), "epoch": epoch,
                 "val_loss": val_loss,
                 "action_min": train_ds.action_min, "action_max": train_ds.action_max},
                os.path.join(cfg.training.output_dir, f"epoch_{epoch}.pt"),
            )

    if env_eval_enabled and getattr(env_eval_cfg, "async_cpu", False):
        num_final_evals = getattr(env_eval_cfg, "num_final_evals", env_eval_cfg.num_episodes)
        ck = os.path.join(cfg.training.output_dir, "eval_final.pt")
        torch.save({"model": ema.averaged_model.state_dict(), "cfg": dict(cfg),
                    "epoch": cfg.training.num_epochs - 1, "val_loss": val_loss,
                    "action_min": train_ds.action_min, "action_max": train_ds.action_max}, ck)
        d = os.path.join(cfg.training.log_dir, "eval_final")
        print(f"[final eval] running {num_final_evals}-episode CPU eval, waiting for "
              f"{len(pending_evals)} pending periodic eval(s) as well")
        pending_evals.append(("final", launch_cpu_eval(
            ck, d, num_final_evals, getattr(env_eval_cfg, "randomize_init_state", True),
            int(getattr(env_eval_cfg, "cpu_threads_per_task", 6))), d, ck))
        for ep_, proc_, dir_, ck_ in pending_evals:
            proc_.wait()
            summary = read_cpu_eval(dir_)
            if summary is None:
                print(f"[warn] CPU eval {ep_} failed (rc={proc_.returncode}), see {dir_}/eval.out")
                continue
            rate = _record_eval(ep_, summary, ck_)
            if ep_ == "final":
                print(f"[final eval] success_rate={rate:.1%}")
            if rate > best_success_rate:
                best_success_rate = rate
                shutil.copyfile(ck_, os.path.join(cfg.training.output_dir, "best_success_rate.pt"))
                print(f"[{ep_}] new best success-rate checkpoint saved (success_rate={rate:.1%})")
        if wandb_run is not None and reward_history:
            wandb.log({"final_eval_on_env": max(reward_history)})
    elif env_eval_enabled:
        try:
            num_final_evals = getattr(env_eval_cfg, "num_final_evals", env_eval_cfg.num_episodes)
            print(f"[final eval] running {num_final_evals}-episode env rollout eval "
                  f"(matches the reference repo's post-training eval_on_env(num_evals=num_final_evals))")
            final_success_rate = run_env_eval(
                ema.averaged_model, cfg, train_ds.action_min, train_ds.action_max, device,
                num_episodes=num_final_evals,
            )
            reward_history.append(final_success_rate)
            print(f"[final eval] success_rate={final_success_rate:.1%}")

            with open(reward_history_csv_path, "a", newline="") as f:
                csv.writer(f).writerow(["final", final_success_rate])

            if wandb_run is not None:
                wandb.log({"final_eval_on_env": max(reward_history), "epoch": cfg.training.num_epochs})

            if final_success_rate > best_success_rate:
                best_success_rate = final_success_rate
                torch.save(
                    {"model": ema.averaged_model.state_dict(), "cfg": dict(cfg),
                     "epoch": cfg.training.num_epochs - 1, "success_rate": final_success_rate,
                     "action_min": train_ds.action_min, "action_max": train_ds.action_max},
                    os.path.join(cfg.training.output_dir, "best_success_rate.pt"),
                )
                print(f"[final eval] new best success-rate checkpoint saved "
                      f"(success_rate={final_success_rate:.1%})")
        except Exception as e:
            print(f"[warn] final env rollout evaluation failed, skipping: {e}")

    writer.close()
    if wandb_run is not None:
        wandb.finish()
    if reward_history:
        print(f"[done] best env rollout success_rate over training: {max(reward_history):.1%} "
              f"(from {len(reward_history)} evaluation, see logs/reward_history.csv)")
    save_release_checkpoint(cfg.training.output_dir, "libero_goal")
    print("[done] training complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="path to a YAML config, e.g. configs/primary/method/libero_method.yaml")
    parser.add_argument("--seed", type=int, default=None, help="training seed (default: training.seed of the config)")
    args = parser.parse_args()
    main(args.config, args.seed)