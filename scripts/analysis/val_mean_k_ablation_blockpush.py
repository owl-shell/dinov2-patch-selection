import json, os, sys
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts/analysis"); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
from src.models.scorer import select_adaptive_k
from compute_val_mean_k import val_dataset

torch.set_num_threads(2)
OUT = "results/secondary/selection_statistics/val_mean_k_ablation_blockpush.json"
T, KMIN, KMAX, N_SAMPLES = 0.1, 8, 160, 400


@torch.no_grad()
def measure(ck):
    pi = PatchSelectionInference(ck, device="cpu"); m, cfg = pi.model, pi.cfg
    ds = val_dataset("blockpush", cfg)
    V = int(getattr(cfg.data, "num_views", 1)); oh = int(getattr(cfg.data, "obs_horizon", 1))
    C = max(1, V // oh)
    idx = np.random.default_rng(0).choice(len(ds), size=min(N_SAMPLES, len(ds)), replace=False)
    ks = {c: [] for c in range(C)}
    for i in idx:
        img = ds[int(i)]["obs_image"]; img = img.reshape(-1, *img.shape[-3:])
        scores, _, _ = m.score_patches(img)
        _, _, _, k = select_adaptive_k(scores, threshold=0.9, min_k=KMIN, max_k=KMAX, temperature=T)
        for v, kv in enumerate(k.tolist()):
            ks[v % C].append(kv)
    res = {"checkpoint": ck, "T": T, "k_max": KMAX, "val_samples": int(len(idx)), "val_split_size": int(len(ds))}
    for c, vals in ks.items():
        a = np.asarray(vals, dtype=float)
        res[f"camera_{c}"] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": int(a.min()), "max": int(a.max()),
                              "cap_rate": float((a >= KMAX).mean()), "n_images": int(a.size),
                              "k_round": int(round(float(a.mean())))}
    return res


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        with open("results/secondary/selection_statistics/val_mean_k.json") as f:
            ref = json.load(f)["blockpush"]["42"]
        got = measure(ref["checkpoint"])
        print("recomputed:", got); print("stored    :", ref)
        same = got == ref
        print("identical to the stored entry:", same); sys.exit(0 if same else 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        with open(OUT) as f:
            out = json.load(f)
    else:
        out = {}
    for s in (42, 43, 44):
        key, ck = f"method_s{s}", f"checkpoints_ablation_blockpush_method_s{s}/epoch_199.pt"
        if key in out or not os.path.exists(ck):
            print("skip", key, "(done)" if key in out else "(no checkpoint yet)", flush=True)
            continue
        out[key] = measure(ck)
        print(key, {c: (v["mean"], v["cap_rate"]) for c, v in out[key].items() if c.startswith("camera_")}, flush=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)
