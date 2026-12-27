import argparse
import json
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.inference.policy_wrapper import PatchSelectionInference


def run_episode(policy: PatchSelectionInference, env, replan_every: int,
                 num_inference_steps: int = None, obs_horizon: int = 1,
                 full_episode: bool = False):
    obs_image = env.reset()  # (V, H, W, 3) uint8
    if hasattr(policy, "begin_episode"):
        policy.begin_episode(obs_image)  # perturbation test only: per-episode placement
    history = deque([obs_image] * obs_horizon, maxlen=obs_horizon)
    action_chunk = None
    chunk_ptr = 0

    while True:
        if action_chunk is None or chunk_ptr >= replan_every:
            policy_obs = (np.concatenate(list(history), axis=0) if obs_horizon > 1
                           else obs_image)
            action_chunk = policy.predict(policy_obs, None, num_inference_steps=num_inference_steps)
            chunk_ptr = 0

        action = action_chunk[chunk_ptr]
        chunk_ptr += 1

        obs_image, done, info = env.step(action)
        history.append(obs_image)

        if not full_episode and env.check_success():
            break
        if done:
            break

    return env.get_episode_metrics()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--max_episode_steps", type=int, default=300)
    parser.add_argument("--replan_every", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    print(f"[eval] loading checkpoint {args.checkpoint}")
    policy = PatchSelectionInference(args.checkpoint, device=args.device)

    print(f"[eval] creating Block Pushing environment")
    from src.inference.blockpush_env_wrapper import BlockPushRolloutEnv
    env = BlockPushRolloutEnv(
        image_size=policy.image_size, max_episode_steps=args.max_episode_steps,
        seed=args.seed,
    )

    obs_horizon = getattr(policy.cfg.data, "obs_horizon", 1)
    if obs_horizon > 1:
        print(f"[eval] obs_horizon={obs_horizon} - stacking a rolling multi-camera history each replan")

    episodes = []
    for ep in range(args.num_episodes):
        metrics = run_episode(policy, env, args.replan_every, args.num_inference_steps,
                               obs_horizon=obs_horizon, full_episode=True)
        episodes.append(metrics)
        print(f"[eval] episode {ep + 1}/{args.num_episodes}: "
              f"{'SUCCESS' if metrics['success'] else 'fail':>7}  "
              f"moved={metrics['moved']}/2  entered={metrics['entered']}/2")

    env.close()

    successes = [m["success"] for m in episodes]
    moved = [m["moved"] for m in episodes]
    entered = [m["entered"] for m in episodes]
    summary = {
        "success_rate": float(np.mean(successes)),
        "moved_mean": float(np.mean(moved)),
        "entered_mean": float(np.mean(entered)),
    }

    print(f"\n[eval] ===== OUR metric (binary: both blocks, different targets) =====")
    print(f"  success_rate:  {summary['success_rate']:.1%}  ({sum(successes)}/{len(successes)} episodes)")
    print(f"\n[eval] ===== REFERENCE metrics (train_policy.py:431-432) =====")
    print(f"  moved   mean:  {summary['moved_mean']:.3f} / 2 blocks  ({summary['moved_mean']/2:.1%})")
    print(f"  entered mean:  {summary['entered_mean']:.3f} / 2 blocks  ({summary['entered_mean']/2:.1%})")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "checkpoint": args.checkpoint,
                "num_episodes": args.num_episodes, **summary,
                "per_episode": episodes,
            }, f, indent=2)
        print(f"\n[eval] saved results -> {args.output_json}")


if __name__ == "__main__":
    main()
