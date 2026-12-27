"""Does the scorer keep selecting the same patches when the image is perturbed?"""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis")); sys.path.insert(0, os.path.join(ROOT, "scripts", "evaluation")); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
from src.inference.perturb import Perturber
from src.models.scorer import select_adaptive_k
from compute_val_mean_k import CKPT, RULE, val_dataset
from controls_jobs import CUBE_FINAL

N_SAMPLES = 200
CONDS = [f"{k}:{v}" for k, vs in {"brightness": ["0.6", "0.8", "1.3"], "noise": ["0.02", "0.05", "0.1"],
                                   "occlusion": ["0.05", "0.1", "0.2"], "distractor": ["2", "4", "8"]}.items() for v in vs]


def selections(model, imgs, T, kmax):
    scores, _, _ = model.score_patches(imgs)
    idx, _, valid, k = select_adaptive_k(scores, threshold=0.9, min_k=8, max_k=kmax, temperature=T)
    return [set(idx[i, :int(k[i])].tolist()) for i in range(len(k))], k.tolist()


@torch.no_grad()
def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    out_p = "results/secondary/selection_statistics/perturb_iou.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    if os.path.exists(out_p):
        with open(out_p) as f:
            out = json.load(f)
    else:
        out = {}
    jobs = []
    for s in (42, 43, 44):
        jobs.append(("pusht", f"main_s{s}", CKPT["pusht"][s]))
        b = f"checkpoints_ablation_pusht_method_s{s}/epoch_99.pt"
        if os.path.exists(b):
            jobs.append(("pusht", f"R_method_s{s}", b))
        jobs.append(("cube", f"final_s{s}", CUBE_FINAL[s]))
        jobs.append(("blockpush", f"best_s{s}", CKPT["blockpush"][s]))
        jobs.append(("libero", f"best_s{s}", CKPT["libero"][s]))
    only = set(sys.argv[1:])
    for task, tag, ck in jobs:
        if only and task not in only:
            continue
        T, kmax = RULE[task]
        pi = PatchSelectionInference(ck, device="cpu"); m, cfg = pi.model, pi.cfg
        ds = val_dataset(task, cfg)
        idx = np.random.default_rng(0).choice(len(ds), size=min(N_SAMPLES, len(ds)), replace=False)
        imgs = []
        for i in idx:
            x = ds[int(i)]["obs_image"]; imgs.append(x.reshape(-1, *x.shape[-3:])[-1])  # newest frame (first camera)
        clean = torch.stack(imgs)
        s_clean, k_clean = selections(m, clean, T, kmax)
        res = {}
        for cond in CONDS:
            pert = []
            for img in clean:
                p = Perturber(cond); p.begin_episode((img * 255).byte().numpy()); pert.append(p(img[None])[0])
            s_p, k_p = selections(m, torch.stack(pert), T, kmax)
            iou = np.array([len(a & b) / max(1, len(a | b)) for a, b in zip(s_clean, s_p)])
            dk = np.abs(np.array(k_p) - np.array(k_clean))
            res[cond] = {"iou_mean": float(iou.mean()), "iou_sd": float(iou.std(ddof=1)), "dk_mean": float(dk.mean()),
                         "k_clean_mean": float(np.mean(k_clean)), "k_pert_mean": float(np.mean(k_p)), "n_images": int(len(iou))}
        out.setdefault(task, {})[tag] = {"checkpoint": ck, "T": T, "k_max": kmax, **res}
        print(task, tag, {c: round(r["iou_mean"], 3) for c, r in res.items()}, flush=True)
        with open(out_p, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
