"""Deployment profile, second protocol, on one GPU (an RTX 3090 in the paper)."""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis")); os.chdir(ROOT)
ROUNDS = int(os.environ.get("PROF_ROUNDS", 5))
os.environ["PROF_WARM"] = os.environ.get("PROF_WARM", "10")
os.environ["PROF_ITERS"] = os.environ.get("PROF_ITERS", "20")
import profile_latency_first_protocol as P   # reads PROF_WARM / PROF_ITERS at import
from src.inference.policy_wrapper import PatchSelectionInference
from src.models.patch_selection import PatchSelection
from src.utils.config import load_config
from compute_val_mean_k import CKPT, RULE, val_dataset

torch.set_num_threads(1)


def timed_raw(fn, warm=P.WARM, iters=P.ITERS):
    for _ in range(warm):
        fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(ts)), "sd_ms": float(np.std(ts, ddof=1)), "raw": ts}


P.timed = timed_raw   # profile() looks timed up at call time


def main():
    torch.backends.cudnn.benchmark = False
    gpu = torch.cuda.get_device_name(0)
    out_p = os.environ.get("PROF_OUT") or f"results/secondary/resources/latency_profile_{gpu.replace(' ', '_')}.json"
    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    out = {"protocol": f"batch 1, {P.STEPS} denoising updates, {ROUNDS} interleaved rounds x ({P.WARM} warm-up + {P.ITERS} "
                       f"timed calls) per arm and component, synchronize per call, one intra-op thread, only the measured "
                       f"arm on the GPU", "gpu": gpu, "cpu_affinity": sorted(os.sched_getaffinity(0))}
    for task in (sys.argv[1:] or ["pusht", "blockpush", "cube", "libero"]):
        T, kmax = RULE[task]
        pi = PatchSelectionInference(CKPT[task][42], device="cpu"); cfg = pi.cfg
        item = val_dataset(task, cfg)[0]
        obs = item["obs_image"].unsqueeze(0)
        goal = item.get("goal_image"); goal = goal.unsqueeze(0) if goal is not None else None
        top_k0 = pi.model.top_k
        arms = {}

        def set_hard():
            cfg.scorer["adaptive_k"] = True; cfg.scorer["adaptive_k_temperature"] = T
            cfg.scorer["adaptive_k_min"] = 8; cfg.scorer["adaptive_k_max"] = kmax
            cfg.scorer["top_k"] = top_k0; pi.model.top_k = top_k0
            return pi.model, cfg

        def set_all256():
            cfg.scorer["adaptive_k"] = False; cfg.scorer["top_k"] = 256; pi.model.top_k = 256
            return pi.model, cfg
        arms["hard_subset"] = set_hard
        arms["gated_all256"] = set_all256
        for arm in ("ungated_pool", "dense"):
            if arm == "dense" and task not in ("pusht", "cube"):
                continue
            c2 = load_config(P.CKPT_CFG[task]); c2.scorer["enabled"] = False
            if arm == "dense":
                c2.policy_transformer["dense_patches"] = True
            m2 = PatchSelection(c2).eval()
            arms[arm] = (lambda m=m2, c=c2: (m, c))
        rounds = {a: [] for a in arms}
        for rnd in range(ROUNDS):
            for arm, setup in arms.items():
                m, c = setup()
                res = P.profile(m, c, obs, goal, f"{task} {arm} round {rnd + 1}")
                m.to("cpu"); torch.cuda.empty_cache()
                rounds[arm].append(res)
        rows = {}
        for arm, rs in rounds.items():
            row = {}
            for comp, v in rs[0].items():
                if isinstance(v, dict):
                    raw = [x for r in rs for x in r[comp]["raw"]]
                    row[comp] = {"mean_ms": float(np.mean(raw)), "sd_ms": float(np.std(raw, ddof=1)), "n": len(raw)}
                else:
                    row[comp] = v
            row["peak_mem_MiB_rounds"] = [r["peak_mem_MiB"] for r in rs]
            row["full_call_round_means"] = [r["full_call"]["mean_ms"] for r in rs]
            rows[arm] = row
            print(task, arm, {k: (v["mean_ms"] if isinstance(v, dict) else v) for k, v in row.items()
                              if k not in ("peak_mem_MiB_rounds",)}, flush=True)
        out[task] = rows
        with open(out_p, "w") as f:
            json.dump(out, f, indent=1)
        del pi, arms; torch.cuda.empty_cache()
    print("wrote", out_p)


if __name__ == "__main__":
    main()
