"""Per-camera mean adaptive budget on validation frames, per seed."""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
from src.models.scorer import select_adaptive_k

CKPT = {
    "pusht": {42: "models/pusht_method_s42_best.pt", 43: "models/pusht_method_s43_best.pt",
              44: "models/pusht_method_s44_best.pt"},
    "blockpush": {42: "models/blockpush_method_s42_best.pt", 43: "models/blockpush_method_s43_best.pt",
                  44: "models/blockpush_method_s44_best.pt"},
    "cube": {42: "checkpoints_cube_method_s42/best_success_rate.pt", 43: "models/cube_method_s43_best.pt",
             44: "models/cube_method_s44_best.pt"},
    "libero": {42: "models/libero_method_s42_best.pt", 43: "models/libero_method_s43_best.pt",
               44: "models/libero_method_s44_best.pt"},
}
RULE = {"pusht": (0.05, 128), "blockpush": (0.1, 160), "cube": (0.1, 160), "libero": (0.1, 160)}
N_SAMPLES = 400


def val_dataset(task, cfg):
    d = cfg.data
    common = dict(zarr_path=d.zarr_path, image_size=d.image_size, action_horizon=d.action_horizon,
                  action_dim=d.action_dim, split="val", train_val_split=d.train_val_split,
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


@torch.no_grad()
def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    tasks = sys.argv[1:] or list(CKPT)
    out_p = "results/secondary/selection_statistics/val_mean_k.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    if os.path.exists(out_p):
        with open(out_p) as f:
            out = json.load(f)
    else:
        out = {}
    for task in tasks:
        T, kmax = RULE[task]
        for seed, ck in CKPT[task].items():
            pi = PatchSelectionInference(ck, device="cpu")
            m, cfg = pi.model, pi.cfg
            ds = val_dataset(task, cfg)
            V = int(getattr(cfg.data, "num_views", 1)); oh = int(getattr(cfg.data, "obs_horizon", 1))
            C = max(1, V // oh)
            idx = np.random.default_rng(0).choice(len(ds), size=min(N_SAMPLES, len(ds)), replace=False)
            ks = {c: [] for c in range(C)}
            for i in idx:
                img = ds[int(i)]["obs_image"]
                img = img.reshape(-1, *img.shape[-3:])                    # (V, 3, H, W)
                scores, _, _ = m.score_patches(img)
                _, _, _, k = select_adaptive_k(scores, threshold=0.9, min_k=8, max_k=kmax, temperature=T)
                for v, kv in enumerate(k.tolist()):
                    ks[v % C].append(kv)
            res = {}
            for c, vals in ks.items():
                a = np.asarray(vals, dtype=float)
                res[f"camera_{c}"] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": int(a.min()),
                                      "max": int(a.max()), "cap_rate": float((a >= kmax).mean()),
                                      "n_images": int(a.size), "k_round": int(round(float(a.mean())))}
            out.setdefault(task, {})[str(seed)] = {"checkpoint": ck, "T": T, "k_max": kmax, "val_samples": int(len(idx)),
                                                   "val_split_size": int(len(ds)), **res}
            print(task, seed, {c: (r["mean"], r["k_round"], r["cap_rate"]) for c, r in res.items()}, flush=True)
            with open(out_p, "w") as f:
                json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
