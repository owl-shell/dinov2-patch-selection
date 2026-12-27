import os
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")  # headless offscreen rendering

_THIRD_PARTY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "third_party_envs"))
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)


class CubeRolloutEnv:
    def __init__(self, image_size: int = 224, max_episode_steps: int = 300,
                 reward_task_id: int = 5, seed: int | None = None):
        import envs.cube.cube_env  # noqa: F401 - registers 'cube-double-v1' with gymnasium
        import gymnasium as gym

        self.image_size = image_size
        self.max_episode_steps = max_episode_steps
        self._step_count = 0
        self._last_reward = -2.0
        self._seed = seed
        self._episode_count = 0
        self._movement_threshold = 1e-3
        self._init_positions = None
        self._moved_flags = None
        self._entered_flags = None

        self.env = gym.make(
            "cube-double-v1", reward_task_id=reward_task_id,
            max_episode_steps=max_episode_steps, mode="task",
            width=image_size, height=image_size,
        )

    def reset(self) -> np.ndarray:
        self._step_count = 0
        self._last_reward = -2.0
        reset_seed = None if self._seed is None else self._seed + self._episode_count
        self._episode_count += 1
        obs, info = self.env.reset(seed=reset_seed)
        n = int(self.env.unwrapped._num_cubes)
        self._init_positions = np.asarray([
            self.env.unwrapped._data.joint(f"object_joint_{i}").qpos[:3].copy()
            for i in range(n)
        ])
        self._moved_flags = np.zeros(n, dtype=bool)
        self._entered_flags = np.zeros(n, dtype=bool)
        return self._extract_image(obs)

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_reward = float(reward)
        self._update_counters()
        self._step_count += 1
        timed_out = self._step_count >= self.max_episode_steps
        return self._extract_image(obs), bool(terminated or truncated or timed_out), info

    def _update_counters(self) -> None:
        u = self.env.unwrapped
        n = int(u._num_cubes)
        cur = np.asarray([u._data.joint(f"object_joint_{i}").qpos[:3] for i in range(n)])
        deltas = np.linalg.norm(cur[:, :2] - self._init_positions[:, :2], axis=1)
        self._moved_flags |= deltas > self._movement_threshold
        self._entered_flags |= np.asarray(u._compute_successes(), dtype=bool)

    @property
    def _last_moved(self) -> int:
        return 0 if self._moved_flags is None else int(self._moved_flags.sum())

    @property
    def _last_entered(self) -> int:
        return 0 if self._entered_flags is None else int(self._entered_flags.sum())

    def _extract_image(self, obs) -> np.ndarray:
        if isinstance(obs, dict) and "pixels" in obs:
            img = np.asarray(obs["pixels"])
        else:
            img = np.asarray(self.env.render())
        # 'pixels' is float32 in [0, 255], like obses/*.pth in the dataset
        return np.clip(img, 0, 255).astype(np.uint8)  # (H, W, 3) uint8

    def check_success(self) -> bool:
        return self._last_reward >= -0.5

    def get_episode_metrics(self) -> dict:
        return {
            "success": bool(self._last_reward >= -0.5),
            "moved": int(getattr(self, "_last_moved", 0)),
            "entered": int(getattr(self, "_last_entered", 0)),
        }

    def close(self):
        self.env.close()
