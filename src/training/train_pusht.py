"""Push-T version of src/training/train_libero.py (LIBERO-Goal)."""

import argparse
import csv
import os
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

from src.data.pusht_dataset import PushTZarrDataset, collate_fn
from src.models.patch_selection import PatchSelection
from src.training.losses import diffusion_bc_loss
from src.utils.config import apply_seed, load_config
from src.utils.deploy import save_release_checkpoint
from src.utils.ema import EMAModel
from src.utils.visualization import visualize_patch_selection

try:
    from src.inference.pusht_env_wrapper import PushTRolloutEnv
    from scripts.evaluation.evaluate_pusht_success_rate import run_episode, load_init_state
    from src.inference.policy_wrapper import PatchSelectionInference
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
    total_loss, total_bc, total_mask_distill, total_score_distill, total_k, n = \
        0.0, 0.0, 0.0, 0.0, 0.0, 0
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
def run_env_eval(model, cfg, action_min, action_max, device, num_episodes=None,
                  full_episode=True):
    env_cfg = cfg.env_eval
    if num_episodes is None:
        num_episodes = env_cfg.num_episodes
    was_training = model.training
    model.eval()

    policy = PatchSelectionInference.from_live_model(model, cfg, action_min, action_max, device)
    init_eval_args = argparse.Namespace(
        goal_zarr_path=env_cfg.goal_zarr_path, goal_episode_idx=env_cfg.goal_episode_idx,
    )
    init_state = load_init_state(init_eval_args)
    env = PushTRolloutEnv(
        image_size=cfg.data.image_size, max_episode_steps=env_cfg.max_episode_steps,
        init_state=init_state,
    )

    obs_horizon = getattr(cfg.data, "obs_horizon", 1)
    episodes = []
    for _ in range(num_episodes):
        episodes.append(run_episode(policy, env, env_cfg.replan_every,
                                     obs_horizon=obs_horizon, full_episode=full_episode))
    env.close()

    if not full_episode:
        raise ValueError(
            "run_env_eval(full_episode=False) cannot produce the reference metric: "
            "early exit on success truncates the episode, so final_coverage/entered "
            "are not comparable to the reference repo. Use full_episode=True."
        )

    import numpy as _np
    metrics = {
        # fraction of episodes whose coverage crosses 0.95
        "success_rate": float(sum(e["success"] for e in episodes) / max(1, len(episodes))),
        "final_coverage_mean": float(_np.mean([e["final_coverage"] for e in episodes])),
        "max_coverage_mean": float(_np.mean([e["max_coverage"] for e in episodes])),
        "max_coverage_min": float(_np.min([e["max_coverage"] for e in episodes])),
        "max_coverage_max": float(_np.max([e["max_coverage"] for e in episodes])),
        "avg_reward": float(_np.mean([e["reward_sum"] for e in episodes])),
    }
    metrics["ref_metric"] = metrics["final_coverage_mean"]
    metrics["ref_metric_name"] = "final coverage mean"

    if was_training:
        model.train()
    return metrics


def main(config_path: str, seed=None, split_seed=None):
    cfg = apply_seed(load_config(config_path), seed, split_seed)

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
    if subset_num_episodes is not None or subset_fraction < 1.0:
        print(f"[setup] SUBSET MODE - subset_fraction={subset_fraction} "
              f"subset_num_episodes={subset_num_episodes}")

    print(f"[setup] loading dataset from {cfg.data.zarr_path}")
    obs_horizon = getattr(cfg.data, "obs_horizon", 1)
    if obs_horizon > 1:
        num_views = getattr(cfg.data, "num_views", 1)
        assert num_views == obs_horizon, (
            f"data.obs_horizon={obs_horizon} stacks that many frames into the obs token "
            f"dimension PatchSelection reads as data.num_views (see PushTZarrDataset's docstring) "
            f"- they must match, got num_views={num_views}."
        )
    split_seed = getattr(cfg.data, "split_seed", None)
    split_seed = cfg.training.seed if split_seed is None else split_seed
    print(f"[setup] train/val split seed={split_seed} (training.seed={cfg.training.seed})")
    train_ds = PushTZarrDataset(
        zarr_path=cfg.data.zarr_path, image_size=cfg.data.image_size,
        action_horizon=cfg.data.action_horizon, action_dim=cfg.data.action_dim,
        split="train", train_val_split=cfg.data.train_val_split, seed=split_seed,
        subset_fraction=subset_fraction, subset_num_episodes=subset_num_episodes,
        obs_horizon=obs_horizon, augment=getattr(cfg.data, "augment", False),
    )
    val_ds = PushTZarrDataset(
        zarr_path=cfg.data.zarr_path, image_size=cfg.data.image_size,
        action_horizon=cfg.data.action_horizon, action_dim=cfg.data.action_dim,
        split="val", train_val_split=cfg.data.train_val_split, seed=split_seed,
        subset_fraction=subset_fraction, subset_num_episodes=subset_num_episodes,
        obs_horizon=obs_horizon,
    )
    print(f"[setup] train steps={len(train_ds)}  val steps={len(val_ds)}")

    accum = int(getattr(cfg.training, "grad_accum_steps", 1))
    assert cfg.training.batch_size % accum == 0, "batch_size must be divisible by grad_accum_steps"
    train_loader = DataLoader(
        train_ds, batch_size=cfg.training.batch_size // accum, shuffle=True,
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
          f"(DINOv2 trainable={cfg.dinov2.trainable}, goal_conditioning={model.goal_conditioning})")

    ema = EMAModel(model, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999,
                    update_after_step=0)

    optimizer = build_optimizer(model, cfg)
    n_opt = len(train_loader) // accum
    total_steps = n_opt * cfg.training.num_epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(cfg.training.warmup_steps, total_steps)
    )

    writer = SummaryWriter(log_dir=cfg.training.log_dir)
    wandb_run = init_wandb(cfg)

    metrics_csv_path = os.path.join(cfg.training.log_dir, "metrics.csv")
    with open(metrics_csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_bc_loss", "train_mask_distill_loss",
                                 "train_score_distill_loss", "val_loss", "val_bc_loss",
                                 "val_mask_distill_loss", "val_score_distill_loss", "val_avg_k_used"])

    reward_history_csv_path = os.path.join(cfg.training.log_dir, "reward_history.csv")
    with open(reward_history_csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "success_rate", "final_coverage_mean", "max_coverage_mean", "avg_reward"])

    global_step = 0
    best_val_loss = float("inf")
    reward_history = []
    # tracks ref_metric (mean final coverage), not the success rate
    best_ref_metric = float("-inf")
    env_eval_cfg = getattr(cfg, "env_eval", None)
    env_eval_enabled = env_eval_cfg is not None and getattr(env_eval_cfg, "enabled", False)
    if env_eval_enabled and not _ENV_EVAL_AVAILABLE:
        print("[warn] env_eval.enabled=true but the simulator stack isn't importable "
              "(pymunk/pygame/shapely/scikit-image) - pip install pymunk pygame shapely "
              "scikit-image. Continuing WITHOUT environment rollout evaluation.")
        env_eval_enabled = False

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
        epoch_loss_sum, epoch_bc_sum, epoch_mask_distill_sum, epoch_score_distill_sum, epoch_loss_count = \
            0.0, 0.0, 0.0, 0.0, 0

        skip_stage1 = bool(getattr(cfg.training, "skip_warmup_updates", False)) and model.in_warmup
        if skip_stage1:
            for _ in range(n_opt):
                scheduler.step()
                ema.step(model)
                global_step += 1
            print(f"[train] epoch {epoch}: stage-1 updates skipped (training.skip_warmup_updates)")

        micro = 0
        for batch in ([] if skip_stage1 else pbar):
            if micro >= n_opt * accum:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            loss, loss_dict = diffusion_bc_loss(model, batch)

            if micro % accum == 0:
                optimizer.zero_grad(set_to_none=True)
            if accum > 1:
                (loss / accum).backward()
            else:
                loss.backward()
            micro += 1
            stepped = micro % accum == 0
            if stepped:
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

            if stepped and global_step % cfg.training.log_every == 0:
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

            if stepped:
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
        print(f"[epoch {epoch}] val_loss={val_loss:.4f} (bc={val_metrics['bc_loss']:.4f}, "
              f"mask_distill={val_metrics['mask_distill_loss']:.4f}, "
              f"score_distill={val_metrics['score_distill_loss']:.4f}, "
              f"avg_k_used={val_metrics['avg_k_used']:.1f})  time={epoch_time:.1f}s")

        with open(metrics_csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss_avg, train_bc_avg, train_mask_distill_avg,
                                     train_score_distill_avg, val_loss, val_metrics["bc_loss"],
                                     val_metrics["mask_distill_loss"], val_metrics["score_distill_loss"],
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
                        if vis_image.dim() == 4:  # obs_horizon>1 - visualize only the latest frame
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

        _eval_skip_before = int(getattr(env_eval_cfg, "skip_before_epoch", 0)) if env_eval_enabled else 0
        if env_eval_enabled and epoch < _eval_skip_before and ((epoch + 1) % env_eval_cfg.eval_every_epochs == 0):
            print(f"[epoch {epoch}] env rollout eval SKIPPED "
                  f"(env_eval.skip_before_epoch={_eval_skip_before}; tau still annealing, "
                  f"so a rollout number here would not be comparable to the later ones)")
        if (env_eval_enabled and epoch >= _eval_skip_before
                and ((epoch + 1) % env_eval_cfg.eval_every_epochs == 0)):
            try:
                m = run_env_eval(
                    ema.averaged_model, cfg, train_ds.action_min, train_ds.action_max, device
                )
                success_rate = m["success_rate"]
                ref_metric = m["ref_metric"]
                # reward_history holds ref_metric (mean final coverage)
                reward_history.append(ref_metric)
                print(f"[epoch {epoch}] env rollout {m['ref_metric_name']}={ref_metric:.4f} "
                      f"(best so far: {max(reward_history):.4f}) | "
                      f"binary success_rate={success_rate:.1%}")

                with open(reward_history_csv_path, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, success_rate, m["final_coverage_mean"], m["max_coverage_mean"], m["avg_reward"]])

                if wandb_run is not None:
                    wandb.log({"eval/success_rate": success_rate,
                               "eval/ref_metric": ref_metric, "eval/final_coverage_mean": m["final_coverage_mean"], "eval/max_coverage_mean": m["max_coverage_mean"], "eval/avg_reward": m["avg_reward"]}, step=global_step)

                if ref_metric > best_ref_metric:
                    best_ref_metric = ref_metric
                    torch.save(
                        {"model": ema.averaged_model.state_dict(), "cfg": dict(cfg), "epoch": epoch,
                         "val_loss": val_loss, "success_rate": success_rate,
                         "ref_metric": ref_metric, "ref_metric_name": m["ref_metric_name"],
                         "action_min": train_ds.action_min, "action_max": train_ds.action_max},
                        os.path.join(cfg.training.output_dir, "best_success_rate.pt"),
                    )
                    print(f"[epoch {epoch}] new best checkpoint on the reference metric "
                          f"({m['ref_metric_name']}={ref_metric:.4f}, "
                          f"binary success_rate={success_rate:.1%})")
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

    if env_eval_enabled:
        try:
            num_final_evals = getattr(env_eval_cfg, "num_final_evals", env_eval_cfg.num_episodes)
            print(f"[final eval] running {num_final_evals}-episode env rollout eval "
                  f"(matches the reference repo's post-training eval_on_env(num_evals=num_final_evals))")
            m = run_env_eval(
                ema.averaged_model, cfg, train_ds.action_min, train_ds.action_max, device,
                num_episodes=num_final_evals, full_episode=True,
            )
            final_ref = m["ref_metric"]
            reward_history.append(final_ref)
            print(f"[final eval] {m['ref_metric_name']}={final_ref:.4f}  "
                  f"binary success_rate={m['success_rate']:.1%}  |  final_coverage_mean={m['final_coverage_mean']:.4f}  max_coverage_mean={m['max_coverage_mean']:.4f}  avg_reward={m['avg_reward']:.4f}")
            print(f"[final eval] final_eval_on_env (max over all evals, the reported "
                  f"number) = {max(reward_history):.4f}")

            with open(reward_history_csv_path, "a", newline="") as f:
                csv.writer(f).writerow(["final", m["success_rate"], m["final_coverage_mean"], m["max_coverage_mean"], m["avg_reward"]])

            if wandb_run is not None:
                wandb.log({"final_eval_on_env": max(reward_history),
                           "epoch": cfg.training.num_epochs})

            if final_ref > best_ref_metric:
                best_ref_metric = final_ref
                torch.save(
                    {"model": ema.averaged_model.state_dict(), "cfg": dict(cfg),
                     "epoch": cfg.training.num_epochs - 1, "success_rate": m["success_rate"],
                     "ref_metric": final_ref, "ref_metric_name": m["ref_metric_name"],
                     "action_min": train_ds.action_min, "action_max": train_ds.action_max},
                    os.path.join(cfg.training.output_dir, "best_success_rate.pt"),
                )
                print(f"[final eval] new best checkpoint on the reference metric "
                      f"({m['ref_metric_name']}={final_ref:.4f})")
        except Exception as e:
            print(f"[warn] final env rollout evaluation failed, skipping: {e}")

    writer.close()
    if wandb_run is not None:
        wandb.finish()
    if reward_history:
        # reward_history holds the mean final coverage, not the success rate
        print(f"[done] final_eval_on_env = max final coverage mean over training: "
              f"{max(reward_history):.4f} "
              f"(from {len(reward_history)} evaluation(s), see {reward_history_csv_path}) "
              f"- matches the reference repo's train_policy.py:652-657")
    save_release_checkpoint(cfg.training.output_dir, "pusht")
    print("[done] training complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="path to a YAML config, e.g. configs/primary/method/pusht_method.yaml")
    parser.add_argument("--seed", type=int, default=None, help="training seed (default: training.seed of the config)")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="seed of the train/validation split (default: the training seed)")
    args = parser.parse_args()
    main(args.config, args.seed, args.split_seed)
