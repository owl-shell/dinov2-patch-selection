#!/usr/bin/env python3
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.config import load_config
from src.models.patch_selection import PatchSelection


def count_parameters(model):
    """Count total and trainable parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_params(num_params):
    """Format parameter count in human-readable format."""
    if num_params >= 1e9:
        return f"{num_params / 1e9:.2f}B"
    elif num_params >= 1e6:
        return f"{num_params / 1e6:.2f}M"
    elif num_params >= 1e3:
        return f"{num_params / 1e3:.2f}K"
    else:
        return str(num_params)
# ---------------------------------------------------------------------------


DATASETS = {
    "pusht": ("src.data.pusht_dataset", "PushTZarrDataset"),
    "cube": ("src.data.cube_dataset", "CubeZarrDataset"),
    "blockpush": ("src.data.blockpush_dataset", "BlockPushZarrDataset"),
    "libero": ("src.data.libero_dataset", "LiberoGoalZarrDataset"),
}


def guess_env(cfg_path, cfg):
    name = os.path.basename(cfg_path).lower()
    for key in ("libero", "blockpush", "cube", "pusht"):
        if key in name or key in str(getattr(cfg.data, "zarr_path", "")).lower():
            return key
    raise ValueError(f"cannot tell which env {cfg_path} is")


def one_real_observation(cfg, env, device, goal_conditioning):
    """One real frame, preprocessed by the project's own Dataset class."""
    import importlib
    mod, cls = DATASETS[env]
    Dataset = getattr(importlib.import_module(mod), cls)
    ds = Dataset(
        zarr_path=cfg.data.zarr_path,
        image_size=cfg.data.image_size,
        action_horizon=cfg.data.action_horizon,
        action_dim=cfg.data.action_dim,
        split="val",
        train_val_split=getattr(cfg.data, "train_val_split", 0.9),
        seed=getattr(cfg.training, "seed", 42),
        obs_horizon=getattr(cfg.data, "obs_horizon", 1),
        augment=False,
        **({"num_goal_views": getattr(cfg.data, "num_goal_views", 1)} if env == "libero" else {}),
    )
    sample = ds[0]
    obs = sample["obs_image"].unsqueeze(0).to(device)      # (1, V, C, H, W) or (1, C, H, W)
    goal = None
    if goal_conditioning:
        assert "goal_image" in sample, (
            f"model.goal_conditioning is True but the {env} dataset sample has no "
            f"goal_image (keys: {sorted(sample)})")
        goal = sample["goal_image"].unsqueeze(0).to(device)
    return obs, goal, len(ds)


def timed_repeats(fn, num_warmup, num_benchmark, device, repeats):
    out = []
    for _ in range(repeats):
        out.append(timed(fn, num_warmup, num_benchmark, device)[2])
    return out


def summarise(latencies):
    import statistics as st
    mean = st.mean(latencies)
    sd = st.stdev(latencies) if len(latencies) > 1 else 0.0
    return mean, sd, min(latencies), max(latencies)


def timed(fn, num_warmup, num_benchmark, device):
    """The reference's timing loop, structurally unchanged."""
    with torch.no_grad():
        for _ in range(num_warmup):
            fn()
            torch.cuda.synchronize() if device.type == "cuda" else None

    torch.cuda.synchronize() if device.type == "cuda" else None
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_benchmark):
            fn()
            torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.perf_counter() - start_time

    freq = num_benchmark / elapsed
    return elapsed, freq, 1000.0 / freq


def report(cfg_path, device_str, num_warmup=50, num_benchmark=50, dense_arm=True,
           repeats=5, steps=None):
    cfg = load_config(cfg_path)
    if steps is not None:
        cfg.diffusion.num_inference_steps = int(steps)
    env = guess_env(cfg_path, cfg)
    device = torch.device(device_str)

    print("=" * 72)
    print(f"CONFIG: {cfg_path}   (env: {env})")
    print("=" * 72)
    print(f"Device: {device}" + (f"  [{torch.cuda.get_device_name(device)}]"
                                 if device.type == "cuda" else ""))
    print("NOTE: the reference paper's Table 3 was measured on an NVIDIA H200.")
    print("      Absolute ms are NOT comparable across machines.")

    model = PatchSelection(cfg).to(device).eval()
    enc_params = [p for n, p in model.named_parameters() if n.startswith("dinov2.")]
    pol_params = [p for n, p in model.named_parameters() if not n.startswith("dinov2.")]
    assert enc_params, "no dinov2.* parameters found -- the split below would be wrong"

    def split_count(params):
        return (sum(p.numel() for p in params),
                sum(p.numel() for p in params if p.requires_grad))

    enc_total, enc_trainable = split_count(enc_params)
    model_total, model_trainable = split_count(pol_params)
    combined_total, combined_trainable = count_parameters(model)
    assert combined_total == enc_total + model_total

    print("\n" + "=" * 60)
    print("MODEL PARAMETER COUNTS")
    print("=" * 60)
    for label, (t, tr) in (("Encoder (frozen DINOv2)", (enc_total, enc_trainable)),
                           ("Policy Model", (model_total, model_trainable)),
                           ("Combined (Encoder + Policy)", (combined_total, combined_trainable))):
        print(f"\n{label}:")
        print(f"  Total parameters:     {format_params(t):>10} ({t:,})")
        print(f"  Trainable parameters: {format_params(tr):>10} ({tr:,})")

    obs, goal, n_val = one_real_observation(cfg, env, device, model.goal_conditioning)
    n_patches = (cfg.data.image_size // cfg.data.patch_size) ** 2
    n_steps = cfg.diffusion.num_inference_steps

    print("\n" + "=" * 60)
    print("INFERENCE SPEED BENCHMARK")
    print("=" * 60)
    print(f"  batch size              1          (as in the reference script)")
    print(f"  warmup / timed iters    {num_warmup} / {num_benchmark}    (as in the reference script)")
    print(f"  one call predicts       1 action chunk of {cfg.data.action_horizon} steps, NOT amortised")
    print(f"  denoising steps         {n_steps}")
    print(f"  obs tensor              {tuple(obs.shape)}  (obs_horizon={getattr(cfg.data,'obs_horizon',1)}, "
          f"num_views={getattr(cfg.data,'num_views',1)})")
    print(f"  patch grid              {n_patches} patches @ {cfg.data.patch_size}px / {cfg.data.image_size}px")
    print(f"  goal conditioning       {model.goal_conditioning}"
          + (f"  goal tensor {tuple(goal.shape)}" if goal is not None else ""))
    print(f"  observation source      dataset '{env}' val split ({n_val} samples), augment=False")

    with torch.no_grad():
        flat, B, V = model._flatten_views(obs)
        scores, _, _ = model.score_patches(flat)
        _, k_used = model._encode_obs_from_scores(flat, scores)
    print(f"  patches actually kept   avg_k_used = {k_used:.1f} of {n_patches}"
          f"  ({100.0*k_used/n_patches:.1f}%)")

    results = {}

    # 1) policy only: encoder output served from cache
    with torch.no_grad():
        cached = model.dinov2.forward_patch_tokens(flat)
    real_fwd = model.dinov2.forward_patch_tokens

    def stub(x):
        # only for the observation pass; a goal pass has another batch and has to run
        return cached if x.shape == flat.shape else real_fwd(x)

    model.dinov2.forward_patch_tokens = stub
    try:
        lat = timed_repeats(lambda: model.predict_action_chunk(obs, goal),
                            num_warmup, num_benchmark, device, repeats)
    finally:
        model.dinov2.forward_patch_tokens = real_fwd
    m, sd, lo, hi = summarise(lat)
    results["policy_only"] = (m, sd, lo, hi, lat)
    print(f"\nPolicy Model Only (no vision encoder), {repeats} repeats:")
    print(f"  Latency per call:  {m:.3f} ms   sd {sd:.3f}   range [{lo:.3f}, {hi:.3f}]")
    print(f"  Control frequency: {1000.0/m:.2f} Hz")

    # 2) full pipeline
    lat = timed_repeats(lambda: model.predict_action_chunk(obs, goal),
                        num_warmup, num_benchmark, device, repeats)
    m, sd, lo, hi = summarise(lat)
    results["full"] = (m, sd, lo, hi, lat)
    print(f"\nFull Pipeline (Encoder + Policy), {repeats} repeats:")
    print(f"  Latency per call:  {m:.3f} ms   sd {sd:.3f}   range [{lo:.3f}, {hi:.3f}]")
    print(f"  Control frequency: {1000.0/m:.2f} Hz")
    print(f"  -> vision encoder accounts for {m - results['policy_only'][0]:.3f} ms "
          f"({100.0*(m - results['policy_only'][0])/m:.1f}% of the pipeline)")

    # 3) dense: all patches, selection off
    if dense_arm:
        cfg_dense = load_config(cfg_path)
        if steps is not None:
            cfg_dense.diffusion.num_inference_steps = int(steps)
        cfg_dense.scorer.adaptive_k = False
        cfg_dense.scorer.top_k = n_patches
        dense = PatchSelection(cfg_dense).to(device).eval()
        dense.load_state_dict(model.state_dict(), strict=False)
        lat = timed_repeats(lambda: dense.predict_action_chunk(obs, goal),
                            num_warmup, num_benchmark, device, repeats)
        md, sdd, lod, hid = summarise(lat)
        results["dense"] = (md, sdd, lod, hid, lat)
        print(f"\nDENSE baseline (all {n_patches} patches, selection disabled), {repeats} repeats:")
        print(f"  Latency per call:  {md:.3f} ms   sd {sdd:.3f}   range [{lod:.3f}, {hid:.3f}]")
        print(f"  Control frequency: {1000.0/md:.2f} Hz")
        delta = md - results["full"][0]
        pooled_sd = (sdd**2 + results["full"][1]**2) ** 0.5
        verdict = ("INSIDE the measurement spread -- no latency claim is supported"
                   if abs(delta) < 2 * pooled_sd else
                   "outside 2x the pooled spread")
        print(f"  -> selection vs dense: {-delta:+.3f} ms, pooled sd {pooled_sd:.3f} -> {verdict}")
        del dense

    if device.type == "cuda":
        print(f"\n  peak CUDA memory allocated: "
              f"{torch.cuda.max_memory_allocated(device)/1e6:.1f} MB")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total Parameters:      {format_params(combined_total)}")
    print(f"Trainable Parameters:  {format_params(combined_trainable)}")
    print(f"Policy-only:     {results['policy_only'][0]:7.2f} ms "
          f"+/- {results['policy_only'][1]:.2f}   ({1000.0/results['policy_only'][0]:.2f} Hz)")
    print(f"Full Pipeline:   {results['full'][0]:7.2f} ms "
          f"+/- {results['full'][1]:.2f}   ({1000.0/results['full'][0]:.2f} Hz)")
    if "dense" in results:
        print(f"Dense patches:   {results['dense'][0]:7.2f} ms "
              f"+/- {results['dense'][1]:.2f}   ({1000.0/results['dense'][0]:.2f} Hz)")
    print("=" * 60 + "\n")
    return dict(config=cfg_path, env=env, device=(torch.cuda.get_device_name(device)
                if device.type == "cuda" else "cpu"), total=combined_total,
                trainable=combined_trainable, enc_total=enc_total,
                pol_total=model_total, pol_trainable=model_trainable,
                k_used=k_used, n_patches=n_patches, steps=n_steps, **results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--steps", default=None,
                    help="override denoising steps; comma-separated runs a sweep, e.g. 16,50,100")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    cfgs = ([args.config] if args.config else
            ["configs/not_released/first_measurement_pusht.yaml", "configs/primary/method/blockpush_method.yaml",
             "configs/not_released/first_measurement_cube.yaml", "configs/not_released/first_measurement_libero.yaml"])
    step_list = ([int(x) for x in str(args.steps).split(",")] if args.steps else [None])
    rows = []
    for nstep in step_list:
        if len(step_list) > 1:
            print("\n" + "#" * 72)
            print(f"# DENOISING STEPS = {nstep}")
            print("#" * 72)
        for c in cfgs:
            try:
                rows.append(report(c, args.device, args.warmup, args.iters,
                                   not args.no_dense, args.repeats, nstep))
            except Exception as e:
                print(f"[skip] {c}: {type(e).__name__}: {e}\n")

    if args.csv and rows:
        import csv as _csv
        with open(args.csv, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["config", "env", "total_params", "trainable_params",
                        "encoder_params", "policy_params", "policy_trainable",
                        "avg_k_used", "n_patches", "denoise_steps",
                        "policy_only_ms", "policy_only_sd", "full_pipeline_ms",
                        "full_pipeline_sd", "dense_ms", "dense_sd", "device"])
            for r in rows:
                w.writerow([r["config"], r["env"], r["total"], r["trainable"],
                            r["enc_total"], r["pol_total"], r["pol_trainable"],
                            f"{r['k_used']:.1f}", r["n_patches"], r["steps"],
                            f"{r['policy_only'][0]:.3f}", f"{r['policy_only'][1]:.3f}",
                            f"{r['full'][0]:.3f}", f"{r['full'][1]:.3f}",
                            f"{r['dense'][0]:.3f}" if "dense" in r else "",
                            f"{r['dense'][1]:.3f}" if "dense" in r else "",
                            r["device"]])
        print(f"[csv] wrote {args.csv}")
