import json, os, sys
import numpy as np, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts/analysis"); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
from src.models.scorer import select_adaptive_k
from compute_val_mean_k import val_dataset
torch.set_num_threads(4)
OUT = "results/secondary/selection_statistics/val_mean_k_ablation_cube.json"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
if os.path.exists(OUT):
    with open(OUT) as f:
        out = json.load(f)
else:
    out = {}
T, KMAX = 0.1, 160
with torch.no_grad():
    for arm in ("method", "nodist"):
        for s in (42, 43, 44):
            key = f"{arm}_s{s}"
            ck = f"checkpoints_ablation_cube_{arm}_s{s}/epoch_199.pt"
            if key in out or not os.path.exists(ck):
                print("skip", key, "(done)" if key in out else "(no checkpoint yet)", flush=True)
                continue
            pi = PatchSelectionInference(ck, device="cpu"); m, cfg = pi.model, pi.cfg
            ds = val_dataset("cube", cfg)
            idx = np.random.default_rng(0).choice(len(ds), size=min(400, len(ds)), replace=False)
            ks = []
            for i in idx:
                img = ds[int(i)]["obs_image"]; img = img.reshape(-1, *img.shape[-3:])
                scores, _, _ = m.score_patches(img)
                _, _, _, k = select_adaptive_k(scores, threshold=0.9, min_k=8, max_k=KMAX, temperature=T)
                ks += k.tolist()
            a = np.asarray(ks, dtype=float)
            out[key] = {"checkpoint": ck, "T": T, "k_max": KMAX, "mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                        "min": int(a.min()), "max": int(a.max()), "cap_rate": float((a >= KMAX).mean()),
                        "floor_rate": float((a <= 8).mean()), "n_images": int(a.size), "val_split_size": int(len(ds))}
            print(key, out[key], flush=True)
            with open(OUT, "w") as f:
                json.dump(out, f, indent=1)
