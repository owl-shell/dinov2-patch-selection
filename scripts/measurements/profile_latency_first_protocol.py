import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis")); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
from src.models.patch_selection import PatchSelection
from src.models.dinov2_encoder import DinoV2Encoder
from src.models.scorer import select_adaptive_k
from src.utils.config import load_config
from compute_val_mean_k import CKPT, RULE, val_dataset

WARM, ITERS, STEPS = int(os.environ.get("PROF_WARM", 50)), int(os.environ.get("PROF_ITERS", 50)), 16
DEV = torch.device("cuda")


def timed(fn, warm=WARM, iters=ITERS):
    for _ in range(warm):
        fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(ts)), "sd_ms": float(np.std(ts, ddof=1))}


def flops_of(fn):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


@torch.no_grad()
def profile(model, cfg, obs, goal, label):
    m = model.eval().to(DEV)
    obs, goal = obs.to(DEV), (goal.to(DEV) if goal is not None else None)
    flat, B, V = m._flatten_views(obs)
    res = {}
    if m.scorer_enabled:
        tokens = m.dinov2.forward_patch_tokens(flat)
        scores, _, _ = m.score_patches(flat)
        res["encoder"] = timed(lambda: m.dinov2.forward_patch_tokens(flat))
        res["scorer"] = timed(lambda: m.score_patches(flat))
        ad = bool(getattr(cfg.scorer, "adaptive_k", False))

        def select():
            if ad:
                idx, _, valid, k = select_adaptive_k(scores, 0.9, cfg.scorer.adaptive_k_min, cfg.scorer.adaptive_k_max,
                                                     cfg.scorer.adaptive_k_temperature)
            else:
                idx = torch.topk(scores, m.top_k, dim=1).indices; valid = None
            sel = DinoV2Encoder.gather_tokens(tokens, idx)
            gate = torch.gather(m.build_mask(scores), 1, idx)
            return sel, gate, valid
        sel, gate, valid = select()
        res["select_gather_gate"] = timed(select)
        kpm = None if valid is None else ~valid
        res["pool_project"] = timed(lambda: m.obs_proj(m.aggregation(sel, key_padding_mask=kpm, soft_mask=gate)))
        res["k_mean"] = float(valid.sum(1).float().mean()) if valid is not None else float(m.top_k)
    else:
        tokens = m.dinov2.forward_patch_tokens(flat)
        res["encoder"] = timed(lambda: m.dinov2.forward_patch_tokens(flat))
        def pool_only():
            if m.dense:
                return m.obs_proj(m.dense_norm(tokens))
            sel = tokens
            if getattr(cfg.scorer, "use_global_context_token", False):
                sel = torch.cat([sel, tokens.mean(dim=1, keepdim=True)], dim=1)
            return m.obs_proj(m.aggregation(sel))
        res["pool_project"] = timed(pool_only)
        res["k_mean"] = 256.0
    obs_token = m.encode_obs(obs); goal_token = m.encode_goal(goal) if m.goal_conditioning else None
    H, A = cfg.data.action_horizon, cfg.data.action_dim
    steps = torch.linspace(m.scheduler.num_train_timesteps - 1, 0, STEPS, device=DEV).long().unique(sorted=True).flip(0)

    def denoise():
        x = torch.randn(1, H, A, device=DEV)
        for i, t in enumerate(steps):
            tb = torch.full((1,), int(t), device=DEV, dtype=torch.long)
            eps = m.noise_head(m.policy_transformer(obs_token, goal_token, m.action_embed(x, tb)))
            x = m.scheduler.step(eps, int(t), x, prev_timestep=int(steps[i + 1]) if i + 1 < len(steps) else -1)
        return x
    res["denoise_16"] = timed(denoise)
    res["full_call"] = timed(lambda: m.predict_action_chunk(obs, goal, num_inference_steps=STEPS))
    torch.cuda.reset_peak_memory_stats(); m.predict_action_chunk(obs, goal, num_inference_steps=STEPS); torch.cuda.synchronize()
    res["peak_mem_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
    res["flops_full_call"] = flops_of(lambda: m.predict_action_chunk(obs, goal, num_inference_steps=STEPS))
    res["trainable_params"] = int(sum(p.numel() for p in m.parameters() if p.requires_grad))
    print(label, {k: (round(v["mean_ms"], 3) if isinstance(v, dict) else v) for k, v in res.items()}, flush=True)
    return res


def main():
    torch.backends.cudnn.benchmark = False
    out_p = os.environ.get("PROF_OUT") or f"results/secondary/resources/latency_profile_first_protocol_{torch.cuda.get_device_name(0).replace(' ', '_')}.json"
    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    out = {"protocol": f"batch 1, {STEPS} denoising updates, {WARM} warm-up + {ITERS} timed calls, synchronize per call",
           "gpu": torch.cuda.get_device_name(0)}
    for task in (sys.argv[1:] or ["pusht", "blockpush", "cube", "libero"]):
        T, kmax = RULE[task]
        pi = PatchSelectionInference(CKPT[task][42], device="cpu"); cfg = pi.cfg
        ds = val_dataset(task, cfg); item = ds[0]
        obs = item["obs_image"].unsqueeze(0)
        goal = item.get("goal_image"); goal = goal.unsqueeze(0) if goal is not None else None
        rows = {}
        cfg.scorer["adaptive_k"] = True; cfg.scorer["adaptive_k_temperature"] = T
        cfg.scorer["adaptive_k_min"] = 8; cfg.scorer["adaptive_k_max"] = kmax
        rows["hard_subset"] = profile(pi.model, cfg, obs, goal, f"{task} hard_subset")
        cfg.scorer["adaptive_k"] = False; cfg.scorer["top_k"] = 256; pi.model.top_k = 256
        rows["gated_all256"] = profile(pi.model, cfg, obs, goal, f"{task} gated_all256")
        for arm, key in (("ungated_pool", "pool"), ("dense", "dense")):
            if arm == "dense" and task not in ("pusht", "cube"):
                continue
            c2 = load_config(CKPT_CFG[task]) ; c2.scorer["enabled"] = False
            if arm == "dense":
                c2.policy_transformer["dense_patches"] = True
            m2 = PatchSelection(c2)
            rows[arm] = profile(m2, c2, obs, goal, f"{task} {arm}")
            del m2; torch.cuda.empty_cache()
        out[task] = rows
        with open(out_p, "w") as f:
            json.dump(out, f, indent=1)
        del pi; torch.cuda.empty_cache()
    print("wrote", out_p)


CKPT_CFG = {"pusht": "configs/primary/method/pusht_method.yaml", "blockpush": "configs/primary/method/blockpush_method.yaml",
            "cube": "configs/primary/method/cube_method.yaml", "libero": "configs/primary/method/libero_method.yaml"}

if __name__ == "__main__":
    main()
