"""Wrapper around PushTEnv for policy rollouts."""

import os

import numpy as np


class PushTRolloutEnv:
    def __init__(self, image_size: int = 224, max_episode_steps: int = 300,
                 init_state=None, sdl_video_driver: str = "dummy"):
        os.environ.setdefault("SDL_VIDEODRIVER", sdl_video_driver)

        from src.inference.pusht_env import PushTEnv

        self.image_size = image_size
        self.max_episode_steps = max_episode_steps
        self.init_state = init_state
        self._step_count = 0

        self.env = PushTEnv(render_size=image_size)

    def reset(self) -> np.ndarray:
        self._step_count = 0
        self.env.reset()
        if self.init_state is not None:
            self.env.set_init_state(self.init_state)
        return self.env.render(mode="rgb_array")

    def step(self, action: np.ndarray):
        """action: (2,) absolute [x, y] target in pixel coordinates (0-512), as stored in the dataset"""
        obs, reward, done, info = self.env.step(action)
        self._step_count += 1
        img = self.env.render(mode="rgb_array")
        timed_out = self._step_count >= self.max_episode_steps
        return img, bool(done or timed_out), info

    def check_success(self) -> bool:
        if not self.env.coverage_arr:
            return False
        return max(self.env.coverage_arr) >= self.env.success_threshold

    def get_episode_metrics(self) -> dict:
        coverage = self.env.coverage_arr
        if not coverage:
            return {"success": False, "max_coverage": 0.0,
                    "final_coverage": 0.0, "reward_sum": 0.0}
        threshold = self.env.success_threshold
        return {
            "success": bool(max(coverage) >= threshold),
            "max_coverage": float(max(coverage)),
            "final_coverage": float(coverage[-1]),
            "reward_sum": float(sum(np.clip(c / threshold, 0.0, 1.0) for c in coverage)),
        }

    def close(self):
        self.env.close()
