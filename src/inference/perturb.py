"""Test-time image perturbations for the robustness evaluation."""
import hashlib

import numpy as np
import torch

KINDS = ("brightness", "noise", "occlusion", "distractor")


class Perturber:
    def __init__(self, spec: str):
        kind, level = spec.split(":")
        if kind not in KINDS:
            raise ValueError(f"EVAL_PERTURB kind {kind!r} not in {KINDS}")
        self.kind, self.level = kind, float(level)
        self.ep_seed, self.calls, self.static = 0, 0, None
        self.spec = spec

    def begin_episode(self, first_obs) -> None:
        arr = np.ascontiguousarray(np.asarray(first_obs))
        self.ep_seed = int.from_bytes(hashlib.sha1(arr.tobytes()).digest()[:4], "little")
        self.calls, self.static = 0, None

    def _static(self, H: int, W: int):
        if self.static is not None:
            return self.static
        rng = np.random.default_rng(self.ep_seed)
        if self.kind == "occlusion":
            s = max(1, int(round(np.sqrt(self.level) * H)))
            self.static = [(int(rng.integers(0, H - s + 1)), int(rng.integers(0, W - s + 1)), s)]
        elif self.kind == "distractor":
            d = max(2, int(round(0.10 * H)))
            items = []
            for i in range(int(self.level)):
                left = bool(rng.integers(0, 2))
                x0, x1 = (0, int(0.25 * W) - d) if left else (int(0.75 * W), W - d)
                y = int(rng.integers(0, max(1, int(0.30 * H) - d + 1)))
                x = int(rng.integers(x0, max(x0 + 1, x1 + 1)))
                c1, c2 = rng.random(3), rng.random(3)
                cell = int(rng.integers(3, 8))
                yy, xx = np.mgrid[0:d, 0:d]
                checker = ((yy // cell + xx // cell) % 2)[None].astype(np.float32)
                tex = checker * c1[:, None, None] + (1 - checker) * c2[:, None, None]
                items.append((y, x, torch.from_numpy(tex.astype(np.float32))))
            self.static = items
        else:
            self.static = []
        return self.static

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (..., 3, H, W) float in [0, 1], returns a perturbed copy"""
        x = obs.clone()
        H, W = x.shape[-2], x.shape[-1]
        if self.kind == "brightness":
            x = x * self.level
        elif self.kind == "noise":
            g = torch.Generator().manual_seed((self.ep_seed * 1000003 + self.calls) % (2 ** 63))
            x = x + self.level * torch.randn(x.shape, generator=g).to(x.device, x.dtype)
        elif self.kind == "occlusion":
            for (y, xx, s) in self._static(H, W):
                x[..., :, y:y + s, xx:xx + s] = 0.5
        elif self.kind == "distractor":
            for (y, xx, tex) in self._static(H, W):
                d = tex.shape[-1]
                x[..., :, y:y + d, xx:xx + d] = tex.to(x.device, x.dtype)
        self.calls += 1
        return x.clamp(0.0, 1.0)


def make_perturber(spec):
    return Perturber(spec) if spec else None
