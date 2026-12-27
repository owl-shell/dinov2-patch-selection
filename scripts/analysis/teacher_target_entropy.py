"""Two facts about the data and the distillation target."""
import json, os, sys
import numpy as np
import torch
import zarr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts/analysis"); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
import compute_val_mean_k as C

OUT = "results/secondary/selection_statistics/teacher_target_entropy.json"
N_SAMPLES = 400


def dataset(task, cfg, split):
    """same constructor arguments as compute_val_mean_k.val_dataset, for either split"""
    d = cfg.data
    common = dict(zarr_path=d.zarr_path, image_size=d.image_size, action_horizon=d.action_horizon,
                  action_dim=d.action_dim, split=split, train_val_split=d.train_val_split,
                  subset_fraction=getattr(d, "subset_fraction", 1.0),
                  subset_num_episodes=getattr(d, "subset_num_episodes", None),
                  obs_horizon=getattr(d, "obs_horizon", 1))
    if task == "pusht":
        from src.data.pusht_dataset import PushTZarrDataset as DS
        split_seed = getattr(d, "split_seed", None)
        return DS(seed=cfg.training.seed if split_seed is None else split_seed, **common)
    if task == "blockpush":
        from src.data.blockpush_dataset import BlockPushZarrDataset as DS
        return DS(seed=cfg.training.seed, **common)
    if task == "cube":
        from src.data.cube_dataset import CubeZarrDataset as DS
        return DS(seed=cfg.training.seed, **common)
    from src.data.libero_dataset import LiberoGoalZarrDataset as DS
    return DS(seed=cfg.training.seed, subset_first_n_per_task=getattr(d, "subset_first_n_per_task", None),
              fixed_goal_per_task=getattr(d, "fixed_goal_per_task", False),
              num_goal_views=getattr(d, "num_goal_views", 1), **common)


def n_episodes(ds):
    return int(np.unique(np.asarray(ds.episode_id_per_step)[np.asarray(ds.valid_steps)]).size)


def entropy(p):
    p = p.double()
    return -(p * p.clamp_min(1e-300).log()).sum(-1)


def stats(a):
    a = np.asarray(a, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": float(a.min()), "max": float(a.max())}


@torch.no_grad()
def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        with open(OUT) as f:
            out = json.load(f)
    else:
        out = {}
    for task in (sys.argv[1:] or list(C.CKPT)):
        ck = C.CKPT[task][42]
        pi = PatchSelectionInference(ck, device="cpu")
        m, cfg = pi.model, pi.cfg
        ee = np.asarray(zarr.open(cfg.data.zarr_path, mode="r")["episode_ends"][:])
        val, train = dataset(task, cfg, "val"), dataset(task, cfg, "train")
        rec = dict(out.get(task, {}))
        rec.update({"checkpoint": ck, "split_seed": int(getattr(cfg.data, "split_seed", None) or cfg.training.seed),
               "zarr_path": cfg.data.zarr_path, "episodes_in_file": int(len(ee)), "frames_in_file": int(ee[-1]),
               "train_val_split": float(cfg.data.train_val_split),
               "train_episodes": n_episodes(train), "val_episodes": n_episodes(val),
               "train_samples": int(len(train)), "val_samples": int(len(val)),
               "demos_per_task": getattr(val, "demos_per_task", None)})
        if isinstance(rec["demos_per_task"], (np.ndarray, list, tuple, dict)):
            rec["demos_per_task"] = json.loads(json.dumps(rec["demos_per_task"], default=lambda o: np.asarray(o).tolist()))
        if "entropy_as_trained" in rec:
            out[task] = rec
            print(task, "counts refreshed:", {k: rec[k] for k in ("episodes_in_file", "frames_in_file", "train_episodes",
                                                                 "val_episodes", "train_samples", "val_samples",
                                                                 "demos_per_task")}, flush=True)
            with open(OUT, "w") as f:
                json.dump(out, f, indent=1)
            continue
        idx = np.random.default_rng(0).choice(len(val), size=min(N_SAMPLES, len(val)), replace=False)
        h_tr, h_n1, top_tr, top_n1, dmax = [], [], [], [], 0.0
        for j, i in enumerate(idx):
            img = val[int(i)]["obs_image"]
            img = img.reshape(-1, *img.shape[-3:])                                        # (V, 3, H, W)
            a_tr = m.dinov2.get_cls_attention_to_patches(img, allow_grad=False)            # target as trained, rows sum to 1
            _, a_n1 = m.dinov2.forward_patch_tokens_and_cls_attention(img, apply_norm1=True)   # DINOv2's own map
            if j < 5:
                _, a_chk = m.dinov2.forward_patch_tokens_and_cls_attention(img, apply_norm1=False)
                dmax = max(dmax, float((a_chk - a_tr).abs().max()))
            h_tr += entropy(a_tr).tolist(); h_n1 += entropy(a_n1).tolist()
            top_tr += a_tr.double().topk(10, dim=-1).values.sum(-1).tolist()
            top_n1 += a_n1.double().topk(10, dim=-1).values.sum(-1).tolist()
        rec.update({"n_samples": int(len(idx)), "n_images": int(len(h_tr)), "n_patches": int(a_tr.shape[-1]),
                    "uniform_entropy": float(np.log(a_tr.shape[-1])),
                    "entropy_as_trained": stats(h_tr), "entropy_with_norm1": stats(h_n1),
                    "top10_mass_as_trained": stats(top_tr), "top10_mass_with_norm1": stats(top_n1),
                    "max_abs_diff_no_norm1_path_vs_training_target": dmax})
        out[task] = rec
        print(task, json.dumps(rec), flush=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
