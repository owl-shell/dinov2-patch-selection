import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
from compute_val_mean_k import CKPT, RULE, val_dataset

ARMS = ("policy_only", "full", "all256")


def gpu_state(phys):
    """temperature (C) and graphics clock (MHz) of the physical card, or None if not asked for"""
    if phys is None:
        return None
    out = subprocess.run(["nvidia-smi", "-i", str(phys), "--query-gpu=temperature.gpu,clocks.gr",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    t, c = out.strip().split(",")
    return int(t), int(c)


def cool_down(phys, hot, cool):
    """wait between timing loops if the card is hot, so no loop runs on a throttled clock"""
    st = gpu_state(phys)
    waited = 0.0
    if st is not None and st[0] >= hot:
        t0 = time.time()
        while gpu_state(phys)[0] > cool:
            time.sleep(5)
        waited = time.time() - t0
    return st, waited


def timed_loop(fn, warm, iters):
    for _ in range(warm):
        fn()
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    calls = []
    start = time.perf_counter()
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        calls.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / iters, calls


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="pusht,blockpush,cube,libero")
    ap.add_argument("--steps", default="16,50,100")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results/secondary/resources/step_sweep_reported_checkpoints")
    ap.add_argument("--gpu-phys", default=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    help="nvidia-smi index of the card, for the temperature log")
    ap.add_argument("--hot", type=int, default=78)
    ap.add_argument("--cool", type=int, default=65)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    phys = args.gpu_phys if args.gpu_phys not in (None, "") else None
    meta = {"gpu": gpu, "cpu_affinity": sorted(os.sched_getaffinity(0)), "threads": torch.get_num_threads(),
            "rounds": args.rounds, "warmup": args.warmup, "iters": args.iters,
            "torch": torch.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rows, raw = [], {"meta": meta}

    for task in args.tasks.split(","):
        T, kmax = RULE[task]
        ckpt = CKPT[task][42]
        pi = PatchSelectionInference(ckpt, device="cpu")
        m, cfg = pi.model.eval().to(dev), pi.cfg
        item = val_dataset(task, cfg)[0]
        obs = item["obs_image"].unsqueeze(0).to(dev)
        goal = item.get("goal_image")
        goal = goal.unsqueeze(0).to(dev) if goal is not None else None
        top_k0 = m.top_k

        total = sum(p.numel() for p in m.parameters())
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        enc = sum(p.numel() for n, p in m.named_parameters() if n.startswith("dinov2."))
        pol = total - enc
        pol_trainable = sum(p.numel() for n, p in m.named_parameters()
                            if not n.startswith("dinov2.") and p.requires_grad)

        def use_rule():
            cfg.scorer["adaptive_k"] = True
            cfg.scorer["adaptive_k_temperature"] = T
            cfg.scorer["adaptive_k_min"] = 8
            cfg.scorer["adaptive_k_max"] = kmax
            cfg.scorer["top_k"] = top_k0
            m.top_k = top_k0

        def use_all():
            cfg.scorer["adaptive_k"] = False
            cfg.scorer["top_k"] = 256
            m.top_k = 256

        use_rule()
        flat, _, _ = m._flatten_views(obs)
        scores, _, _ = m.score_patches(flat)
        _, k_used = m._encode_obs_from_scores(flat, scores)
        n_patches = (cfg.data.image_size // cfg.data.patch_size) ** 2
        cached = m.dinov2.forward_patch_tokens(flat)
        real_fwd = m.dinov2.forward_patch_tokens

        def stub(x):
            return cached if x.shape == flat.shape else real_fwd(x)

        print(f"== {task}: {ckpt}  T={T} k in [8,{kmax}]  k on this frame {float(k_used):.1f} of {n_patches}  "
              f"params {total} (trainable {trainable})", flush=True)
        raw[task] = {"checkpoint": ckpt, "rule": {"T": T, "k_min": 8, "k_max": kmax}, "k_used": float(k_used),
                     "obs_shape": list(obs.shape), "goal_shape": list(goal.shape) if goal is not None else None,
                     "steps": {}}

        for steps in [int(s) for s in args.steps.split(",")]:
            def call():
                return m.predict_action_chunk(obs, goal, num_inference_steps=steps)

            lat = {a: [] for a in ARMS}
            log = {a: [] for a in ARMS}
            torch.cuda.reset_peak_memory_stats()
            for rnd in range(args.rounds):
                for arm in ARMS:
                    use_all() if arm == "all256" else use_rule()
                    before, waited = cool_down(phys, args.hot, args.cool)
                    if arm == "policy_only":
                        m.dinov2.forward_patch_tokens = stub
                    try:
                        ms, calls = timed_loop(call, args.warmup, args.iters)
                    finally:
                        m.dinov2.forward_patch_tokens = real_fwd
                    lat[arm].append(ms)
                    log[arm].append({"round": rnd, "ms": ms, "calls": calls, "gpu_before": before,
                                     "gpu_after": gpu_state(phys), "cooled_s": waited})
            use_rule()
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            mean = {a: float(np.mean(lat[a])) for a in ARMS}
            sd = {a: float(np.std(lat[a], ddof=1)) if len(lat[a]) > 1 else 0.0 for a in ARMS}
            print(f"   {steps:3d} steps  policy only {mean['policy_only']:.3f} +- {sd['policy_only']:.3f}   "
                  f"full {mean['full']:.3f} +- {sd['full']:.3f}   all 256 {mean['all256']:.3f} +- {sd['all256']:.3f} ms   "
                  f"peak {peak:.1f} MiB   gpu {gpu_state(phys)}", flush=True)
            raw[task]["steps"][str(steps)] = {"arms": log, "peak_mem_MiB": peak}
            rows.append([ckpt, task, total, trainable, enc, pol, pol_trainable, float(k_used), n_patches, steps,
                         mean["policy_only"], sd["policy_only"], mean["full"], sd["full"], mean["all256"], sd["all256"],
                         peak, f"T={T} k in [8,{kmax}]", gpu])
            # keep what is done so far on disk
            with open(args.out + ".json", "w") as f:
                json.dump(raw, f)
        del pi, m
        torch.cuda.empty_cache()

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(args.out + ".json", "w") as f:
        json.dump(raw, f)
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["checkpoint", "env", "total_params", "trainable_params", "encoder_params", "policy_params",
                    "policy_trainable", "k_used", "n_patches", "denoise_steps", "policy_only_ms", "policy_only_sd",
                    "full_pipeline_ms", "full_pipeline_sd", "all256_ms", "all256_sd", "peak_mem_MiB", "rule", "device"])
        w.writerows(rows)
    print("wrote", args.out + ".csv")


if __name__ == "__main__":
    main()
