import os
import sys

import numpy as np

_THIRD_PARTY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "third_party_envs"))
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)


class BlockPushRolloutEnv:
    def __init__(self, image_size: int = 224, max_episode_steps: int = 300, seed: int | None = None):
        from envs.block_pushing.block_pushing_multimodal import BlockPushMultimodalMultiview

        self.image_size = image_size
        self.max_episode_steps = max_episode_steps
        self._step_count = 0
        self._last_reward = 0.0

        self.env = BlockPushMultimodalMultiview(view_idx=None, image_size=(image_size, image_size))
        if seed is not None:
            self.env.seed(seed)

    def reset(self) -> np.ndarray:
        self._step_count = 0
        self._last_reward = 0.0
        obs = self.env.reset()          # (V, C, H, W) float64 in [0, 1]
        return self._to_hwc_uint8(obs)

    def step(self, action: np.ndarray):
        obs, reward, done, info = self.env.step(action)
        self._last_reward = float(reward)
        self._step_count += 1
        timed_out = self._step_count >= self.max_episode_steps
        return self._to_hwc_uint8(obs), bool(done or timed_out), info

    @staticmethod
    def _to_hwc_uint8(obs: np.ndarray) -> np.ndarray:
        # (V, C, H, W) float in [0,1] -> (V, H, W, C) uint8, the layout of the zarr
        obs_uint8 = np.clip(obs * 255.0, 0, 255).astype(np.uint8)
        return np.transpose(obs_uint8, (0, 2, 3, 1))

    def check_success(self) -> bool:
        return self._last_reward >= 0.5

    def get_episode_metrics(self) -> dict:
        return {
            "success": bool(self._last_reward >= 0.5),
            "moved": int(getattr(self.env, "moved", 0)),
            "entered": int(getattr(self.env, "entered", 0)),
        }

    def close(self):
        pass
