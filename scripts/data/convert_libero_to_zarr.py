import argparse
import os
import sys

import numpy as np
import torch
import zarr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.libero_tasks import TASKS, DEMOS_PER_TASK

IMAGE_SIZE = 224


def demo_dirs(task_dir: str) -> list[str]:
    names = [d for d in os.listdir(task_dir) if d.startswith("demo_")]
    names.sort(key=lambda d: int(d.split("_")[1]))
    return [os.path.join(task_dir, d) for d in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/patch_policy_datasets/libero_dataset/libero_goal")
    ap.add_argument("--out", default="dataset/libero_goal_official_224.zarr")
    ap.add_argument("--max_demos_per_task", type=int, default=None,
                    help="debug only: convert fewer demos per task")
    args = ap.parse_args()

    tasks = []
    for t in TASKS:
        d = os.path.join(args.src, t)
        if not os.path.isdir(d):
            raise FileNotFoundError(
                f"task directory missing: {d}\nCheck --src points at the extracted "
                f"libero_dataset/libero_goal tree."
            )
        tasks.append(d)

    print(f"[convert] scanning {len(tasks)} tasks ...", flush=True)
    plan = []          # (demo_dir, T)
    for ti, td in enumerate(tasks):
        dds = demo_dirs(td)
        if args.max_demos_per_task:
            dds = dds[:args.max_demos_per_task]
        if not args.max_demos_per_task and len(dds) != DEMOS_PER_TASK:
            raise ValueError(
                f"{td}: found {len(dds)} demos, expected {DEMOS_PER_TASK}. "
                f"libero_tasks.DEMOS_PER_TASK and the episode-index mapping assume "
                f"{DEMOS_PER_TASK} per task."
            )
        for dd in dds:
            T = int(np.load(os.path.join(dd, "actions.npy")).shape[0])
            plan.append((dd, T))
        print(f"  [{ti}] {os.path.basename(td)}: {len(dds)} demos", flush=True)

    n_steps = sum(T for _, T in plan)
    n_eps = len(plan)
    print(f"[convert] {n_eps} episodes, {n_steps} steps -> {args.out}", flush=True)
    est = n_steps * 2 * IMAGE_SIZE * IMAGE_SIZE * 3 / 1e9
    print(f"[convert] uncompressed image volume ~{est:.1f} GB (zstd will shrink it)", flush=True)

    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out} already exists - remove it first, deliberately.")

    root = zarr.open(args.out, mode="w")
    images = root.create_array("images", shape=(n_steps, 2, IMAGE_SIZE, IMAGE_SIZE, 3),
                                chunks=(1, 2, IMAGE_SIZE, IMAGE_SIZE, 3), dtype="uint8")
    actions = root.create_array("actions", shape=(n_steps, 7), chunks=(4096, 7), dtype="float32")
    episode_ends = root.create_array("episode_ends", shape=(n_eps,), chunks=(n_eps,), dtype="int64")
    init_states = root.create_array("init_states", shape=(n_eps, 79), chunks=(n_eps, 79), dtype="float32")

    cursor = 0
    ends = np.zeros(n_eps, dtype=np.int64)
    inits = np.zeros((n_eps, 79), dtype=np.float32)
    for ei, (dd, T) in enumerate(plan):
        av = torch.load(os.path.join(dd, "agentview_image.pth"), map_location="cpu").numpy()
        wr = torch.load(os.path.join(dd, "robot0_eye_in_hand_image.pth"), map_location="cpu").numpy()
        act = np.load(os.path.join(dd, "actions.npy")).astype(np.float32)
        st = np.load(os.path.join(dd, "states.npy")).astype(np.float32)
        for name, arr in (("agentview", av), ("wrist", wr)):
            if arr.shape != (T, IMAGE_SIZE, IMAGE_SIZE, 3):
                raise ValueError(
                    f"{dd}: {name} has shape {arr.shape}, expected "
                    f"{(T, IMAGE_SIZE, IMAGE_SIZE, 3)}. This converter exists precisely to "
                    f"guarantee {IMAGE_SIZE}x{IMAGE_SIZE}; refusing to silently resize."
                )
        if act.shape != (T, 7):
            raise ValueError(f"{dd}: actions {act.shape}, expected {(T, 7)}")
        if st.shape[1] != 79:
            raise ValueError(f"{dd}: states dim {st.shape[1]}, expected 79 (mujoco sim state)")

        images[cursor:cursor + T] = np.stack([av, wr], axis=1)
        actions[cursor:cursor + T] = act
        cursor += T
        ends[ei] = cursor
        inits[ei] = st[0]
        if (ei + 1) % 25 == 0 or ei == n_eps - 1:
            print(f"  [{ei + 1}/{n_eps}] {cursor}/{n_steps} steps written", flush=True)

    episode_ends[:] = ends
    init_states[:] = inits
    print(f"[convert] done: {args.out}", flush=True)


if __name__ == "__main__":
    main()
