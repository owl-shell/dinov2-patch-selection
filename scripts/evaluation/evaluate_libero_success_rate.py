"""Rollout helpers for LIBERO."""

import argparse
import json
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.inference.policy_wrapper import PatchSelectionInference


def load_goal_image(args) -> np.ndarray:
    if args.goal_image_path:
        from PIL import Image
        return np.array(Image.open(args.goal_image_path).convert("RGB"))

    import zarr
    root = zarr.open(args.goal_zarr_path, mode="r")
    episode_ends = np.asarray(root["episode_ends"])
    ep = args.goal_episode_idx
    last_step = int(episode_ends[ep]) - 1
    num_goal_views = getattr(args, "num_goal_views", 1)
    if num_goal_views > 1:
        return np.asarray(root["images"][last_step])[:num_goal_views]
    # single-view goal (agentview only): `goal_images`, not `images`
    return np.asarray(root["goal_images"][last_step])


def load_init_state(args):
    if args.goal_image_path:
        return None
    import zarr
    root = zarr.open(args.goal_zarr_path, mode="r")
    if "init_states" not in root:
        print("[eval] WARNING: this zarr has no 'init_states' array (old conversion) - "
              "rollout will use a random initial layout, which will not match the goal "
              "image. Re-run scripts/data/convert_libero_to_zarr.py to regenerate it.")
        return None
    return np.asarray(root["init_states"][args.goal_episode_idx], dtype=np.float32)


def run_episode(policy: PatchSelectionInference, env, goal_image: np.ndarray,
                 replan_every: int, num_inference_steps: int = None, obs_horizon: int = 1):
    obs_image = env.reset()
    history = deque([obs_image] * obs_horizon, maxlen=obs_horizon)
    action_chunk = None
    chunk_ptr = 0
    success = False

    while True:
        if action_chunk is None or chunk_ptr >= replan_every:
            if obs_horizon > 1 or obs_image.ndim == 4:
                policy_obs = np.stack(history, axis=0).reshape(-1, *obs_image.shape[-3:])
            else:
                policy_obs = obs_image
            action_chunk = policy.predict(policy_obs, goal_image, num_inference_steps=num_inference_steps)
            chunk_ptr = 0

        action = action_chunk[chunk_ptr]
        chunk_ptr += 1

        obs_image, done, info = env.step(action)
        history.append(obs_image)

        if env.check_success():
            success = True
            break
        if done:
            break

    return success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--bddl_file", type=str, required=True,
                         help="path to the .bddl file for the task to evaluate on "
                              "(under LIBERO/libero/libero/bddl_files/... after cloning LIBERO)")
    parser.add_argument("--goal_zarr_path", type=str, default=None)
    parser.add_argument("--goal_episode_idx", type=int, default=0)
    parser.add_argument("--goal_image_path", type=str, default=None,
                         help="alternative to --goal_zarr_path: a saved PNG/JPG goal image")
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--max_episode_steps", type=int, default=300)
    parser.add_argument("--replan_every", type=int, default=8,
                         help="re-plan (re-run diffusion sampling) every N executed actions")
    parser.add_argument("--num_inference_steps", type=int, default=None,
                         help="DDPM steps per prediction; fewer = faster rollout, "
                              "defaults to the value in the checkpoint's config")
    parser.add_argument("--robots", type=str, nargs="+", default=["Panda"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_json", type=str, default=None,
                         help="optional path to save per-episode results + success rate as JSON")
    args = parser.parse_args()

    if not args.goal_zarr_path and not args.goal_image_path:
        raise ValueError("pass either --goal_zarr_path (+ --goal_episode_idx) or --goal_image_path")

    print(f"[eval] loading checkpoint {args.checkpoint}")
    policy = PatchSelectionInference(args.checkpoint, device=args.device)

    print(f"[eval] loading goal image")
    goal_image = load_goal_image(args)
    init_state = load_init_state(args)

    num_cameras = getattr(policy.cfg.data, "num_cameras", 1)
    camera_names = ["agentview", "robot0_eye_in_hand"][:num_cameras]
    print(f"[eval] creating LIBERO environment for {args.bddl_file} (cameras={camera_names})")
    from src.inference.libero_env_wrapper import LiberoRolloutEnv
    env = LiberoRolloutEnv(
        bddl_file=args.bddl_file, robots=args.robots, camera_names=camera_names,
        image_size=policy.image_size, max_episode_steps=args.max_episode_steps,
        init_state=init_state,
    )

    obs_horizon = getattr(policy.cfg.data, "obs_horizon", 1)
    if obs_horizon > 1:
        print(f"[eval] obs_horizon={obs_horizon} - stacking a rolling frame history each replan")

    results = []
    for ep in range(args.num_episodes):
        success = run_episode(policy, env, goal_image, args.replan_every,
                               args.num_inference_steps, obs_horizon)
        results.append(success)
        print(f"[eval] episode {ep + 1}/{args.num_episodes}: "
              f"{'SUCCESS' if success else 'fail'}")

    env.close()

    success_rate = float(np.mean(results))
    print(f"\n[eval] success rate: {success_rate:.1%}  ({sum(results)}/{len(results)} episodes)")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "checkpoint": args.checkpoint, "bddl_file": args.bddl_file,
                "num_episodes": args.num_episodes, "success_rate": success_rate,
                "per_episode_success": results,
            }, f, indent=2)
        print(f"[eval] saved results -> {args.output_json}")


if __name__ == "__main__":
    main()