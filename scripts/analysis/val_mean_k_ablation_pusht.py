"""Patches kept by the retrained Push-T arms under the deployed rule."""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts/analysis"); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
from src.models.scorer import select_adaptive_k
from compute_val_mean_k import val_dataset

torch.set_num_threads(4)
OUT = "results/secondary/selection_statistics/val_mean_k_ablation_pusht.json"
T, KMIN, KMAX, N_SAMPLES = 0.05, 8, 128, 400


def measure(ck):
    pi = PatchSelectionInference(ck, device="cpu"); m, cfg = pi.model, pi.cfg
    ds = val_dataset("pusht", cfg)
    idx = np.random.default_rng(0).choice(len(ds), size=min(N_SAMPLES, len(ds)), replace=False)
    ks = []
    with torch.no_grad():
        for i in idx:
            img = ds[int(i)]["obs_image"]; img = img.reshape(-1, *img.shape[-3:])
            scores, _, _ = m.score_patches(img)
            _, _, _, k = select_adaptive_k(scores, threshold=0.9, min_k=KMIN, max_k=KMAX, temperature=T)
            ks += k.tolist()
    a = np.asarray(ks, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": int(a.min()), "max": int(a.max()),
            "cap_rate": float((a >= KMAX).mean()), "floor_rate": float((a <= KMIN).mean()), "n_images": int(a.size),
            "val_split_size": int(len(ds))}


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        with open(OUT) as f:
            out = json.load(f)
    else:
        out = {}
    if sys.argv[1:] == ["--check"]:
        got = measure("checkpoints_ablation_pusht_method_s42/epoch_99.pt")
        print("recomputed:", got); print("stored    :", out.get("method_s42"))
        same = all(got[k] == out["method_s42"][k] for k in got)
        print("identical to the stored entry:", same); sys.exit(0 if same else 1)
    for arm in (sys.argv[1:] or ["norm1"]):
        for s in (42, 43, 44):
            key, ck = f"{arm}_s{s}", f"checkpoints_ablation_pusht_{arm}_s{s}/epoch_99.pt"
            if key in out or not os.path.exists(ck):
                print("skip", key, "(done)" if key in out else "(no checkpoint yet)", flush=True)
                continue
            out[key] = measure(ck)
            print(key, out[key], flush=True)
            with open(OUT, "w") as f:
                json.dump(out, f, indent=1)
