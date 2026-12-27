"""Rollouts of a trained Push-T checkpoint."""

import argparse
import json
import os
import sys
from collections import deque

import numpy as np
import zarr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.inference.policy_wrapper import PatchSelectionInference


def load_init_state(args):
    root = zarr.open(args.goal_zarr_path, mode="r")
    return np.asarray(root["init_states"][args.goal_episode_idx], dtype=np.float32)


def run_episode(policy: PatchSelectionInference, env, replan_every: int,
                 num_inference_steps: int = None, obs_horizon: int = 1,
                 full_episode: bool = False):
    obs_image = env.reset()
    if hasattr(policy, "begin_episode"):
        policy.begin_episode(obs_image)  # perturbation test only: per-episode placement
    history = deque([obs_image] * obs_horizon, maxlen=obs_horizon)
    action_chunk = None
    chunk_ptr = 0

    while True:
        if action_chunk is None or chunk_ptr >= replan_every:
            policy_obs = np.stack(history, axis=0) if obs_horizon > 1 else obs_image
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
    parser.add_argument("--goal_zarr_path", type=str, required=True,
                         help="zarr store from scripts/data/convert_pusht_to_zarr.py - "
                              "source of the init_states used to reset the env")
    parser.add_argument("--goal_episode_idx", type=int, default=0)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--max_episode_steps", type=int, default=300)
    parser.add_argument("--replan_every", type=int, default=5)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--early_stop_on_success", action="store_true",
                         help="stop each episode as soon as coverage crosses 0.95 "
                              "(faster, but makes final_coverage/avg_reward NOT "
                              "comparable to the reference - see run_episode)")
    parser.add_argument("--num_init_states", type=int, default=1,
                         help="how many DIFFERENT starting layouts to cycle through, taken "
                              "from episodes [goal_episode_idx, goal_episode_idx+N). Default 1 "
                              "= every episode starts from the same layout, so the only "
                              "variation is diffusion sampling noise. The reference varies the "
                              "layout per eval batch (train_policy.py:361-362), so >1 is needed "
                              "for a number representative of the task rather than of one layout.")
    args = parser.parse_args()

    print(f"[eval] loading checkpoint {args.checkpoint}")
    policy = PatchSelectionInference(args.checkpoint, device=args.device)

    print(f"[eval] loading init_state (episode {args.goal_episode_idx})")
    init_state = load_init_state(args)

    print(f"[eval] creating Push-T environment")
    from src.inference.pusht_env_wrapper import PushTRolloutEnv
    env = PushTRolloutEnv(
        image_size=policy.image_size, max_episode_steps=args.max_episode_steps,
        init_state=init_state,
    )

    obs_horizon = getattr(policy.cfg.data, "obs_horizon", 1)
    if obs_horizon > 1:
        print(f"[eval] obs_horizon={obs_horizon} - stacking a rolling frame history each replan")

    full_episode = not args.early_stop_on_success
    print(f"[eval] full_episode={full_episode} "
          f"({'reference-comparable coverage metrics' if full_episode else 'fast mode, coverage NOT comparable'})")

    init_states = [init_state]
    if args.num_init_states > 1:
        root = zarr.open(args.goal_zarr_path, mode="r")
        init_states = [
            np.asarray(root["init_states"][args.goal_episode_idx + i], dtype=np.float32)
            for i in range(args.num_init_states)
        ]
        print(f"[eval] cycling through {len(init_states)} starting layouts "
              f"(episodes {args.goal_episode_idx}-{args.goal_episode_idx + args.num_init_states - 1})")

    episodes = []
    for ep in range(args.num_episodes):
        env.init_state = init_states[ep % len(init_states)]
        metrics = run_episode(policy, env, args.replan_every, args.num_inference_steps,
                               obs_horizon, full_episode=full_episode)
        metrics["init_state_idx"] = args.goal_episode_idx + (ep % len(init_states))
        episodes.append(metrics)
        print(f"[eval] episode {ep + 1}/{args.num_episodes} (layout {metrics['init_state_idx']}): "
              f"{'SUCCESS' if metrics['success'] else 'fail':>7}  "
              f"max_cov={metrics['max_coverage']:.3f}  final_cov={metrics['final_coverage']:.3f}")

    env.close()

    successes = [m["success"] for m in episodes]
    max_cov = [m["max_coverage"] for m in episodes]
    final_cov = [m["final_coverage"] for m in episodes]
    reward_sums = [m["reward_sum"] for m in episodes]

    success_rate = float(np.mean(successes))
    summary = {
        "success_rate": success_rate,
        "max_coverage_mean": float(np.mean(max_cov)),
        "max_coverage_min": float(np.min(max_cov)),
        "max_coverage_max": float(np.max(max_cov)),
        "final_coverage_mean": float(np.mean(final_cov)),
        "avg_reward": float(np.mean(reward_sums)),
    }

    print(f"\n[eval] ===== OUR metric (binary, threshold 0.95) =====")
    print(f"  success_rate:        {success_rate:.1%}  ({sum(successes)}/{len(successes)} episodes)")
    print(f"\n[eval] ===== REFERENCE metrics (continuous - train_policy.py:428-429, 492-497) =====")
    print(f"  max_coverage   mean: {summary['max_coverage_mean']:.4f}"
          f"   min: {summary['max_coverage_min']:.4f}   max: {summary['max_coverage_max']:.4f}")
    print(f"  final_coverage mean: {summary['final_coverage_mean']:.4f}")
    print(f"  avg_reward (cumulative return per episode, NOT a percentage): "
          f"{summary['avg_reward']:.2f}")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "checkpoint": args.checkpoint,
                "num_episodes": args.num_episodes,
                "full_episode": full_episode,
                **summary,
                "per_episode": episodes,
            }, f, indent=2)
        print(f"\n[eval] saved results -> {args.output_json}")


if __name__ == "__main__":
    main()
