"""Push-T eval on random starting layouts, in parallel on CPU."""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def worker(args):
    ckpt, episodes, seed_base, threads, rule = args
    import torch
    torch.set_num_threads(threads)
    from src.inference.policy_wrapper import PatchSelectionInference
    from src.inference.pusht_env_wrapper import PushTRolloutEnv
    from scripts.evaluation.evaluate_pusht_success_rate import run_episode

    policy = PatchSelectionInference(ckpt, device="cpu")
    cfg = policy.cfg
    if rule.get("adaptive_k") is not None:
        cfg.scorer["adaptive_k"] = rule["adaptive_k"]
    if rule.get("top_k") is not None:
        cfg.scorer["top_k"] = rule["top_k"]
        policy.model.top_k = rule["top_k"]
    if rule.get("adaptive_k_max") is not None:
        cfg.scorer["adaptive_k_max"] = rule["adaptive_k_max"]
    env = PushTRolloutEnv(image_size=cfg.data.image_size,
                          max_episode_steps=cfg.env_eval.max_episode_steps, init_state=None)
    obs_horizon = getattr(cfg.data, "obs_horizon", 1)
    out = []
    for ep in episodes:
        seed = seed_base + ep
        env.env.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = run_episode(policy, env, cfg.env_eval.replan_every,
                        obs_horizon=obs_horizon, full_episode=True)
        m = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer, bool, np.bool_)) else v)
             for k, v in m.items() if not isinstance(v, (list, np.ndarray))}
        m["episode"], m["layout_seed"] = ep, seed
        out.append(m)
        print(f"[ep {ep}] final_coverage={m['final_coverage']:.3f} max_coverage={m['max_coverage']:.3f}", flush=True)
    env.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--num_episodes", type=int, default=100)
    p.add_argument("--seed_base", type=int, default=100000)
    p.add_argument("--procs", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--adaptive_k", choices=["true", "false"], default=None,
                   help="override the checkpoint's selection rule (default: as trained)")
    p.add_argument("--top_k", type=int, default=None, help="fixed top-k budget override")
    p.add_argument("--adaptive_k_max", type=int, default=None)
    a = p.parse_args()

    rule = {"adaptive_k": None if a.adaptive_k is None else a.adaptive_k == "true",
            "top_k": a.top_k, "adaptive_k_max": a.adaptive_k_max}
    t0 = time.time()
    chunks = [list(range(i, a.num_episodes, a.procs)) for i in range(a.procs)]
    chunks = [c for c in chunks if c]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(chunks)) as pool:
        results = pool.map(worker, [(a.checkpoint, c, a.seed_base, a.threads, rule) for c in chunks])
    eps = sorted((m for r in results for m in r), key=lambda m: m["episode"])

    summary = {
        "checkpoint": a.checkpoint,
        "num_episodes": len(eps),
        "seed_base": a.seed_base,
        "rule_override": rule,
        "final_coverage_mean": float(np.mean([e["final_coverage"] for e in eps])),
        "max_coverage_mean": float(np.mean([e["max_coverage"] for e in eps])),
        "success_rate": float(np.mean([e["success"] for e in eps])),
        "avg_reward": float(np.mean([e["reward_sum"] for e in eps])),
        "minutes": (time.time() - t0) / 60,
        "episodes": eps,
    }
    os.makedirs(os.path.dirname(a.output_json) or ".", exist_ok=True)
    with open(a.output_json, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"=== {a.checkpoint}: final_coverage_mean={summary['final_coverage_mean']:.4f} "
          f"max_coverage_mean={summary['max_coverage_mean']:.4f} "
          f"success_rate={summary['success_rate']:.2f} ({summary['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
