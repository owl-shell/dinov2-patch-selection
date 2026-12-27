import os

import numpy as np


class LiberoRolloutEnv:
    def __init__(self, bddl_file: str, robots=None, camera_names=("agentview", "robot0_eye_in_hand"),
                 image_size: int = 128, max_episode_steps: int = 300,
                 mujoco_gl: str = "osmesa", init_state=None,
                 randomize_init_state: bool = False, seed: int = 0,
                 settle_steps: int = 20, action_dim: int = 7,
                 flip_vertical: bool = False):
        os.environ.setdefault("MUJOCO_GL", mujoco_gl)

        from libero.libero.envs import OffScreenRenderEnv

        import mujoco, robosuite
        if (os.environ.get("LIBERO_ALLOW_OLD_SIM") != "1"
                and (mujoco.__version__ != "3.2.7" or robosuite.__version__ != "1.4.1")):
            raise RuntimeError(
                f"LIBERO needs mujoco 3.2.7 / robosuite 1.4.1 (reference pins), got "
                f"mujoco {mujoco.__version__} / robosuite {robosuite.__version__}. "
                f"Prefix the command with PYTHONPATH=third_party_sim_ref "
                f"(see third_party_sim_ref/README.txt).")

        self.camera_names = list(camera_names)
        self.image_size = image_size
        self.max_episode_steps = max_episode_steps
        self.init_state = init_state
        self.randomize_init_state = randomize_init_state
        self.flip_vertical = flip_vertical
        self._seed = int(seed)
        self._settle_steps = int(settle_steps)
        self._action_dim = int(action_dim)
        self._episode_count = 0
        self._step_count = 0

        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            robots=robots or ["Panda"],
            camera_names=self.camera_names,
            camera_heights=image_size,
            camera_widths=image_size,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
        )

    def _extract_image(self, obs: dict) -> np.ndarray:
        imgs = [obs[f"{name}_image"][::-1].copy() if self.flip_vertical
                else obs[f"{name}_image"].copy()
                for name in self.camera_names]
        if len(imgs) == 1:
            return imgs[0]  # (H, W, 3) uint8
        return np.stack(imgs, axis=0)  # (V, H, W, 3) uint8

    def reset(self) -> np.ndarray:
        self._step_count = 0
        if self.randomize_init_state:
            self._episode_count += 1
            self.env.seed(self._seed + self._episode_count)
            obs = self.env.reset()
            zero_action = np.zeros(self._action_dim, dtype=np.float32)
            for _ in range(self._settle_steps):
                obs, _, _, _ = self.env.step(zero_action)
            return self._extract_image(obs)
        obs = self.env.reset()
        if self.init_state is not None:
            obs = self.env.set_init_state(self.init_state)
        return self._extract_image(obs)

    def step(self, action: np.ndarray):

        obs, reward, done, info = self.env.step(action)
        self._step_count += 1
        img = self._extract_image(obs)
        timed_out = self._step_count >= self.max_episode_steps
        return img, bool(done or timed_out), info

    def check_success(self) -> bool:
        return bool(self.env.check_success())

    def close(self):
        self.env.close()