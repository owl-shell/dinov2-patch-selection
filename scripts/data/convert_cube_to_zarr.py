import argparse
import os
import pickle

import numpy as np
import torch
import zarr
from tqdm import tqdm


def write_array(root, name: str, data: np.ndarray, chunks: tuple):
    if hasattr(root, "create_array"):
        arr = root.create_array(name, shape=data.shape, dtype=data.dtype, chunks=chunks)
        arr[:] = data
    else:
        root.create_dataset(name, data=data, chunks=chunks, dtype=data.dtype)


def convert(raw_dir: str, out_dir: str, max_episodes: int | None = None):
    actions_all = torch.load(os.path.join(raw_dir, "actions.pth"), weights_only=False).numpy()  # (N, T_pad, 5)
    with open(os.path.join(raw_dir, "seq_lengths.pkl"), "rb") as f:
        seq_lengths = pickle.load(f)

    num_episodes = len(seq_lengths)
    if max_episodes is not None:
        num_episodes = min(num_episodes, max_episodes)
    print(f"[convert] {num_episodes} episodes in {raw_dir}")

    all_images, all_actions = [], []
    episode_ends = []
    running_total = 0

    for ep in tqdm(range(num_episodes), desc="episodes"):
        T = int(seq_lengths[ep])
        obs = torch.load(os.path.join(raw_dir, "obses", f"episode_{ep:05d}.pth"),
                          weights_only=False)  # (T_pad, 224, 224, 3) float32 in [1, 255]
        images = np.clip(np.asarray(obs[:T]), 0, 255).astype(np.uint8)
        actions = actions_all[ep, :T].astype(np.float32)

        assert images.shape[0] == T == actions.shape[0], (
            f"episode {ep}: images={images.shape[0]} actions={actions.shape[0]} seq_len={T}"
        )

        all_images.append(images)
        all_actions.append(actions)

        running_total += T
        episode_ends.append(running_total)

    print(f"[convert] concatenating {running_total} total timesteps across "
          f"{len(episode_ends)} episodes...")
    images_arr = np.concatenate(all_images, axis=0)
    actions_arr = np.concatenate(all_actions, axis=0)
    episode_ends_arr = np.asarray(episode_ends, dtype=np.int64)

    os.makedirs(os.path.dirname(out_dir) or ".", exist_ok=True)
    print(f"[convert] writing zarr store to {out_dir} ...")
    root = zarr.open(out_dir, mode="w")
    write_array(root, "images", images_arr, chunks=(1,) + images_arr.shape[1:])
    write_array(root, "actions", actions_arr,
                chunks=(min(4096, actions_arr.shape[0]), actions_arr.shape[1]))
    write_array(root, "episode_ends", episode_ends_arr, chunks=(episode_ends_arr.shape[0],))

    print(f"[convert] done. images={images_arr.shape} actions={actions_arr.shape} "
          f"episodes={len(episode_ends_arr)}")
    print(f"[convert] set data.zarr_path: \"{out_dir}\" in your config to use this.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, required=True,
                         help="unzipped cube_dataset/ directory (from "
                              "huggingface.co/datasets/gaoyuezhou/patch-policy-datasets)")
    parser.add_argument("--out_dir", type=str, default="dataset/cube_dataset.zarr")
    parser.add_argument("--max_episodes", type=int, default=None,
                         help="limit number of episodes processed (for a quick try)")
    args = parser.parse_args()
    convert(args.raw_dir, args.out_dir, args.max_episodes)
