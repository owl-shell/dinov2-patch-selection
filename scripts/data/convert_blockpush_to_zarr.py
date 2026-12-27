import argparse
import os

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
    actions_all = np.load(os.path.join(raw_dir, "multimodal_push_actions.npy"))  # (N, T_pad, 2) float64
    masks_all = np.load(os.path.join(raw_dir, "multimodal_push_masks.npy"))      # (N, T_pad) float64

    num_episodes = actions_all.shape[0]
    if max_episodes is not None:
        num_episodes = min(num_episodes, max_episodes)
    print(f"[convert] {num_episodes} episodes in {raw_dir}")

    all_images, all_actions = [], []
    episode_ends = []
    running_total = 0

    for ep in tqdm(range(num_episodes), desc="episodes"):
        T = int(masks_all[ep].sum())
        obs = torch.load(os.path.join(raw_dir, "obs_multiview", f"{ep:03d}.pth"),
                          weights_only=False).numpy()  # (T_pad, V=2, H, W, 3) uint8
        images = obs[:T]
        actions = (actions_all[ep, :T] / 0.03).astype(np.float32)  # same scale as the reference dataset class

        assert images.shape[0] == T == actions.shape[0], (
            f"episode {ep}: images={images.shape[0]} actions={actions.shape[0]} mask_sum={T}"
        )

        all_images.append(images)
        all_actions.append(actions)

        running_total += T
        episode_ends.append(running_total)

    print(f"[convert] concatenating {running_total} total timesteps across "
          f"{len(episode_ends)} episodes...")
    images_arr = np.concatenate(all_images, axis=0)   # (total, V, H, W, 3) uint8
    actions_arr = np.concatenate(all_actions, axis=0)  # (total, 2) float32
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
                         help="unzipped block_push_dataset/ directory (only "
                              "multimodal_push_{actions,masks}.npy and obs_multiview/ "
                              "are read - obs_whitearm.zip and points/ are unused) "
                              "(from huggingface.co/datasets/gaoyuezhou/patch-policy-datasets)")
    parser.add_argument("--out_dir", type=str, default="dataset/block_push_dataset.zarr")
    parser.add_argument("--max_episodes", type=int, default=None,
                         help="limit number of episodes processed (for a quick try)")
    args = parser.parse_args()
    convert(args.raw_dir, args.out_dir, args.max_episodes)
