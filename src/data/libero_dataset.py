import numpy as np
import torch
import zarr
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
import torchvision.transforms.functional as TF


class LiberoGoalZarrDataset(Dataset):

    def __init__(self, zarr_path: str, image_size: int, action_horizon: int,
                 action_dim: int, split: str = "train", train_val_split: float = 0.95,
                 seed: int = 42, subset_fraction: float = 1.0,
                 subset_num_episodes: int | None = None,
                 subset_first_n_per_task: int | None = None, obs_horizon: int = 1,
                 augment: bool = False, fixed_goal_per_task: bool = False,
                 num_goal_views: int = 1, shift_pad: int = 0):
        super().__init__()
        self.augment = augment
        self.shift_pad = int(shift_pad)
        self.num_goal_views = num_goal_views
        self._jitter_params = ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.08) \
            if augment else None
        self.fixed_goal_per_task = fixed_goal_per_task
        self.root = zarr.open(zarr_path, mode="r")
        self.images = self.root["images"]
        # only needed for the single-view goal (num_goal_views == 1)
        self.goal_images = self.root["goal_images"] if "goal_images" in self.root else None
        self.actions = self.root["actions"]
        self.episode_ends = np.asarray(self.root["episode_ends"])
        # (N, H, W, 3): agentview only; (N, 2, H, W, 3): agentview + wrist
        self.num_cameras = self.images.shape[1] if self.images.ndim == 5 else 1

        assert self.actions.shape[-1] == action_dim, (
            f"config action_dim={action_dim} does not match dataset action_dim="
            f"{self.actions.shape[-1]}"
        )

        self.image_size = image_size
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon

        self.episode_id_per_step, self.episode_start_per_step, self.episode_end_per_step = \
            self._build_step_lookup()

        if self.fixed_goal_per_task:
            from src.utils.libero_tasks import DEMOS_PER_TASK
            num_episodes = len(self.episode_ends)
            assert num_episodes % DEMOS_PER_TASK == 0, (
                f"fixed_goal_per_task assumes {DEMOS_PER_TASK} demos/task (see "
                f"src/utils/libero_tasks.py), got {num_episodes} episodes total - not a "
                f"multiple of {DEMOS_PER_TASK}."
            )
            self.demos_per_task = DEMOS_PER_TASK
            num_tasks = num_episodes // DEMOS_PER_TASK
            self.task_goal_step = np.array(
                [self.episode_ends[t * DEMOS_PER_TASK] - 1 for t in range(num_tasks)]
            )

        num_episodes = len(self.episode_ends)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(num_episodes)
        n_train = int(num_episodes * train_val_split)
        train_eps = set(perm[:n_train].tolist())
        val_eps = set(perm[n_train:].tolist())
        chosen_eps = train_eps if split == "train" else val_eps

        chosen_eps = self._apply_subset(chosen_eps, subset_fraction, subset_num_episodes,
                                         seed, subset_first_n_per_task)

        all_steps = np.arange(self.actions.shape[0])
        keep_mask = np.isin(self.episode_id_per_step, list(chosen_eps))
        self.valid_steps = all_steps[keep_mask]

        acts = np.asarray(self.actions)
        self.action_min = acts.min(axis=0).astype(np.float32)
        self.action_max = acts.max(axis=0).astype(np.float32)
        self.action_range = np.maximum(self.action_max - self.action_min, 1e-6).astype(np.float32)

    @staticmethod
    def _apply_subset(chosen_eps: set, subset_fraction: float,
                       subset_num_episodes: int | None, seed: int,
                       subset_first_n_per_task: int | None = None) -> set:
        eps_list = sorted(chosen_eps)
        if subset_first_n_per_task is not None:
            from src.utils.libero_tasks import TASKS, DEMOS_PER_TASK
            n = max(1, int(subset_first_n_per_task))
            wanted = {t * DEMOS_PER_TASK + i for t in range(len(TASKS)) for i in range(n)}
            kept = wanted & set(eps_list)
            if not kept:
                raise ValueError(
                    f"subset_first_n_per_task={n} selected no episodes from this split "
                    f"(split has {len(eps_list)} episodes). Lower train_val_split or n."
                )
            return kept
        if subset_num_episodes is not None:
            n_keep = max(1, min(subset_num_episodes, len(eps_list)))
        elif subset_fraction < 1.0:
            n_keep = max(1, int(round(len(eps_list) * subset_fraction)))
        else:
            return chosen_eps  # no subsetting requested

        rng = np.random.default_rng(seed + 1)  # different stream from the split rng
        kept = rng.choice(eps_list, size=n_keep, replace=False)
        return set(kept.tolist())

    # per-step lookup tables: episode id, first and last valid step of that episode
    def _build_step_lookup(self):
        n_steps = self.actions.shape[0]
        episode_id = np.zeros(n_steps, dtype=np.int64)
        episode_start = np.zeros(n_steps, dtype=np.int64)
        episode_end = np.zeros(n_steps, dtype=np.int64)
        start = 0
        for ep_idx, end in enumerate(self.episode_ends):
            episode_id[start:end] = ep_idx
            episode_start[start:end] = start
            episode_end[start:end] = end - 1
            start = end
        return episode_id, episode_start, episode_end

    def __len__(self):
        return len(self.valid_steps)

    def _load_image(self, arr, idx):
        img = np.asarray(arr[idx])  # (H, W, 3) uint8
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # (3, H, W)
        if img.shape[-1] != self.image_size or img.shape[-2] != self.image_size:
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0), size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            ).squeeze(0)
        return img

    def _apply_color_jitter(self, obs_image: torch.Tensor) -> torch.Tensor:
        """one random jitter, applied to every frame of the stack"""
        fn_idx, b, c, s, h = ColorJitter.get_params(
            self._jitter_params.brightness, self._jitter_params.contrast,
            self._jitter_params.saturation, self._jitter_params.hue,
        )

        def jitter_one(img: torch.Tensor) -> torch.Tensor:
            for fn_id in fn_idx:
                if fn_id == 0 and b is not None:
                    img = TF.adjust_brightness(img, b)
                elif fn_id == 1 and c is not None:
                    img = TF.adjust_contrast(img, c)
                elif fn_id == 2 and s is not None:
                    img = TF.adjust_saturation(img, s)
                elif fn_id == 3 and h is not None:
                    img = TF.adjust_hue(img, h)
            return img.clamp(0.0, 1.0)

        if obs_image.dim() == 3:
            return jitter_one(obs_image)
        return torch.stack([jitter_one(f) for f in obs_image], dim=0)

    def _load_multiview_image(self, step: int) -> torch.Tensor:
        """(num_cameras, 3, H, W) - self.images[step] is (V, H, W, 3)."""
        imgs = np.asarray(self.images[step])  # (V, H, W, 3) uint8
        out = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0  # (V, 3, H, W)
        if out.shape[-1] != self.image_size or out.shape[-2] != self.image_size:
            out = torch.nn.functional.interpolate(
                out, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )
        return out

    def _load_obs_stack(self, step: int, first_valid: int) -> torch.Tensor:
        if self.obs_horizon == 1 and self.num_cameras == 1:
            return self._load_image(self.images, step)
        steps = [max(step - h, first_valid) for h in range(self.obs_horizon - 1, -1, -1)]
        if self.num_cameras == 1:
            return torch.stack([self._load_image(self.images, s) for s in steps], dim=0)
        return torch.cat([self._load_multiview_image(s) for s in steps], dim=0)

    def _apply_random_shift(self, obs_image: torch.Tensor) -> torch.Tensor:
        """obs_image (3,H,W) or (T*V,3,H,W). same offset for all frames of one camera"""
        p = self.shift_pad
        single = obs_image.dim() == 3
        x = obs_image.unsqueeze(0) if single else obs_image
        n, _, H, W = x.shape
        V = 1 if single else max(1, min(self.num_cameras, n))
        padded = torch.nn.functional.pad(x, (p, p, p, p), mode="replicate")
        out = torch.empty_like(x)
        for v in range(V):
            dy, dx = (int(d) for d in torch.randint(0, 2 * p + 1, (2,)))
            out[v::V] = padded[v::V, :, dy:dy + H, dx:dx + W]
        return out[0] if single else out

    def __getitem__(self, i):
        step = int(self.valid_steps[i])
        first_valid = int(self.episode_start_per_step[step])
        last_valid = int(self.episode_end_per_step[step])

        obs_image = self._load_obs_stack(step, first_valid)
        if self.shift_pad > 0:
            obs_image = self._apply_random_shift(obs_image)
        if self.augment:
            obs_image = self._apply_color_jitter(obs_image)
        if self.fixed_goal_per_task:
            ep = int(self.episode_id_per_step[step])
            task_id = ep // self.demos_per_task
            goal_step = int(self.task_goal_step[task_id])
        else:
            goal_step = step

        if self.num_goal_views > 1:
            # both cameras of the goal frame, from `images`
            goal_image = self._load_multiview_image(goal_step)[:self.num_goal_views]
        else:
            if self.goal_images is None:
                raise KeyError(
                    "num_goal_views=1 needs the zarr's `goal_images` array, which this "
                    "store does not have (it was converted for 2-camera use). Set "
                    "data.num_goal_views=2 to read the goal from `images` instead."
                )
            goal_image = self._load_image(self.goal_images, goal_step)

        # action chunk, padded with the last action at the episode end
        chunk = np.zeros((self.action_horizon, self.action_dim), dtype=np.float32)
        for h in range(self.action_horizon):
            src = min(step + h, last_valid)
            chunk[h] = self.actions[src]
        chunk = 2.0 * (chunk - self.action_min) / self.action_range - 1.0
        action_chunk = torch.from_numpy(chunk)

        return {
            "obs_image": obs_image,        # (3, H, W) float32 in [0, 1]
            "goal_image": goal_image,      # (3, H, W) float32 in [0, 1]
            "action_chunk": action_chunk,  # (action_horizon, action_dim) normalized
        }


def collate_fn(batch):
    return {
        "obs_image": torch.stack([b["obs_image"] for b in batch], dim=0),
        "goal_image": torch.stack([b["goal_image"] for b in batch], dim=0),
        "action_chunk": torch.stack([b["action_chunk"] for b in batch], dim=0),
    }