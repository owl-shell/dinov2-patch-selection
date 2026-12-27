import os

import numpy as np
import torch
import torch.nn.functional as F

from src.models.patch_selection import PatchSelection
from src.utils.config import DotDict


def adapt_legacy_state_dict(state: dict, cfg) -> dict:
    legacy = [k for k in state if k.startswith("scorer.refine_mlp.")]
    if not legacy:
        return state
    if not hasattr(cfg, "scorer"):
        return state
    cfg.scorer["use_dino_attention_input"] = True
    cfg.scorer["soft_mask"] = False
    # that layout multiplied the gate into the features
    cfg.scorer["mask_as_attention_bias"] = False
    renamed = dict(state)
    for k in legacy:
        renamed[k.replace("scorer.refine_mlp.", "scorer.score_mlp.")] = renamed.pop(k)
    print("[inference] legacy checkpoint detected (pre end-to-end architecture): "
          "scorer.refine_mlp -> scorer.score_mlp, use_dino_attention_input=True, "
          "soft_mask=False - evaluated exactly as it was trained.")
    return renamed


def apply_eval_selection_override(cfg, model) -> None:
    env = os.environ
    changed = {}
    if "EVAL_ADAPTIVE_K" in env:
        cfg.scorer["adaptive_k"] = env["EVAL_ADAPTIVE_K"] == "1"; changed["adaptive_k"] = cfg.scorer["adaptive_k"]
    for var, key, cast in (("EVAL_ADAPTIVE_K_TEMPERATURE", "adaptive_k_temperature", float),
                           ("EVAL_ADAPTIVE_K_MAX", "adaptive_k_max", int),
                           ("EVAL_ADAPTIVE_K_MIN", "adaptive_k_min", int)):
        if var in env:
            cfg.scorer[key] = cast(env[var]); changed[key] = cfg.scorer[key]
    if "EVAL_TOP_K" in env:
        cfg.scorer["top_k"] = int(env["EVAL_TOP_K"]); model.top_k = cfg.scorer["top_k"]; changed["top_k"] = model.top_k
    if "EVAL_TORCH_SEED" in env:
        torch.manual_seed(int(env["EVAL_TORCH_SEED"])); np.random.seed(int(env["EVAL_TORCH_SEED"]))
        changed["torch_seed"] = int(env["EVAL_TORCH_SEED"])
    if "EVAL_MASK_FLOOR" in env:
        from src.models import attention_pooling
        attention_pooling.MASK_FLOOR = float(env["EVAL_MASK_FLOOR"]); changed["mask_floor"] = attention_pooling.MASK_FLOOR
    if "EVAL_SELECT_MODE" in env:
        mode = env["EVAL_SELECT_MODE"]
        if mode not in ("learned", "random", "teacher"):
            raise ValueError(f"EVAL_SELECT_MODE={mode!r}")
        cfg.scorer["eval_select_mode"] = mode; changed["select_mode"] = mode
        seed = int(env.get("EVAL_SELECT_SEED", env.get("EVAL_TORCH_SEED", "0")))
        cfg.scorer["eval_select_seed"] = seed; changed["select_seed"] = seed
    #   EVAL_TOP_K_PER_CAMERA "a,b"  fixed top-k per camera (needs EVAL_ADAPTIVE_K=0)
    if "EVAL_TOP_K_PER_CAMERA" in env:
        kpc = [int(x) for x in env["EVAL_TOP_K_PER_CAMERA"].split(",") if x.strip()]
        cfg.scorer["eval_top_k_per_camera"] = kpc; changed["top_k_per_camera"] = kpc
    if "EVAL_GATE" in env:
        if env["EVAL_GATE"] not in ("learned", "ones"):
            raise ValueError(f"EVAL_GATE={env['EVAL_GATE']!r}")
        cfg.scorer["eval_gate_ones"] = env["EVAL_GATE"] == "ones"; changed["gate"] = env["EVAL_GATE"]
    if changed:
        print(f"[inference] eval selection override: {changed}")


class PatchSelectionInference:
    def __init__(self, checkpoint_path: str = None, device: str = "cpu",
                 _model=None, _cfg=None, _action_min=None, _action_max=None):

        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.perturber = None

        if _model is not None:
            self.cfg, self.model = _cfg, _model
            self.action_min, self.action_max = _action_min, _action_max
        else:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

            self.cfg = ckpt["cfg"] if isinstance(ckpt["cfg"], DotDict) else DotDict(ckpt["cfg"])
            state = adapt_legacy_state_dict(ckpt["model"], self.cfg)
            self.model = PatchSelection(self.cfg).to(self.device)
            # strict=False, but only the keys in `allowed` may be missing or unexpected
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            allowed = {"train_progress", "scorer.mask_bias"}
            if set(missing) - allowed or unexpected:
                raise RuntimeError(
                    f"checkpoint does not match the model: missing={list(missing)}, "
                    f"unexpected={list(unexpected)}"
                )
            if "train_progress" in missing:
                # no tau schedule in the checkpoint: use the final tau
                self.model.train_progress.fill_(1.0)
            self.model.eval()

            if "action_min" not in ckpt or "action_max" not in ckpt:
                raise KeyError(
                    "This checkpoint has no 'action_min'/'action_max' - it was saved before "
                    "min-max action normalization was added to src/training/train_libero.py. Retrain (or patch the "
                    "checkpoint file manually with the stats from your training "
                    "LiberoGoalZarrDataset) before using it for deployment, otherwise predicted "
                    "actions will be in the wrong (normalized) scale and will NOT be safe to "
                    "send to the robot."
                )
            self.action_min = np.asarray(ckpt["action_min"], dtype=np.float32)
            self.action_max = np.asarray(ckpt["action_max"], dtype=np.float32)
            # final-eval checkpoints have no val_loss
            vl = ckpt.get("val_loss")
            print(f"[inference] loaded checkpoint (epoch={ckpt.get('epoch')}, "
                  f"val_loss={'n/a' if vl is None else f'{vl:.4f}'}), device={self.device}")
            apply_eval_selection_override(self.cfg, self.model)
            from src.inference.perturb import make_perturber
            self.perturber = make_perturber(os.environ.get("EVAL_PERTURB"))
            if self.perturber is not None:
                print(f"[inference] test-time perturbation: {self.perturber.spec}")

        self.image_size = self.cfg.data.image_size
        self.action_horizon = self.cfg.data.action_horizon
        self.action_dim = self.cfg.data.action_dim

    @classmethod
    def from_live_model(cls, model, cfg, action_min, action_max, device):

        return cls(checkpoint_path=None, device=device, _model=model, _cfg=cfg,
                    _action_min=np.asarray(action_min, dtype=np.float32),
                    _action_max=np.asarray(action_max, dtype=np.float32))

    def _preprocess_image(self, image_hwc_uint8: np.ndarray) -> torch.Tensor:
        """(H, W, 3) uint8 RGB -> (3, image_size, image_size) float in [0, 1]"""
        img = torch.from_numpy(image_hwc_uint8).permute(2, 0, 1).float() / 255.0
        if img.shape[-1] != self.image_size or img.shape[-2] != self.image_size:
            img = F.interpolate(
                img.unsqueeze(0), size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            ).squeeze(0)
        return img

    def begin_episode(self, first_obs) -> None:
        """called by the evaluation loops right after env.reset(); only the perturbation test uses it"""
        if self.perturber is not None:
            self.perturber.begin_episode(first_obs)

    @torch.no_grad()
    def predict(self, obs_image_hwc_uint8: np.ndarray, goal_image_hwc_uint8: np.ndarray | None = None,
                num_inference_steps: int = None) -> np.ndarray:
        if obs_image_hwc_uint8.ndim == 4:
            obs = torch.stack(
                [self._preprocess_image(view) for view in obs_image_hwc_uint8], dim=0
            ).unsqueeze(0).to(self.device)  # (1, V, C, H, W)
        else:
            obs = self._preprocess_image(obs_image_hwc_uint8).unsqueeze(0).to(self.device)
        if self.perturber is not None:
            obs = self.perturber(obs)
        if goal_image_hwc_uint8 is None:
            goal = None
        elif goal_image_hwc_uint8.ndim == 4:
            # (Vg, H, W, 3) multi-camera goal -> (1, Vg, C, H, W)
            goal = torch.stack(
                [self._preprocess_image(view) for view in goal_image_hwc_uint8], dim=0
            ).unsqueeze(0).to(self.device)
        else:
            goal = self._preprocess_image(goal_image_hwc_uint8).unsqueeze(0).to(self.device)

        normalized_chunk = self.model.predict_action_chunk(
            obs, goal, num_inference_steps=num_inference_steps
        )  # (1, H, action_dim), normalized
        normalized_chunk = normalized_chunk.squeeze(0).cpu().numpy()

        # undo the [-1, 1] min-max normalisation
        action_range = self.action_max - self.action_min
        action_chunk = (normalized_chunk + 1.0) / 2.0 * action_range + self.action_min
        return action_chunk  # (H, action_dim)

    @torch.no_grad()
    def get_patch_scores(self, obs_image_hwc_uint8: np.ndarray):
        
        obs = self._preprocess_image(obs_image_hwc_uint8).unsqueeze(0).to(self.device)
        scores, _, _ = self.model.score_patches(obs)
        from src.models.scorer import select_top_k
        topk_idx, topk_scores = select_top_k(scores, self.model.top_k)
        return scores.squeeze(0).cpu().numpy(), topk_idx.squeeze(0).cpu().numpy()