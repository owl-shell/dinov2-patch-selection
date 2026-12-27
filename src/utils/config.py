"""YAML config -> nested object with dot access (cfg.data.image_size)."""

import yaml


class DotDict(dict):
    def __init__(self, d):
        super().__init__(d)
        for k, v in d.items():
            if isinstance(v, dict):
                v = DotDict(v)
            self[k] = v

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    __setattr__ = dict.__setitem__


def load_config(path: str) -> DotDict:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return DotDict(raw)


def apply_seed(cfg: DotDict, seed=None, split_seed=None) -> DotDict:
    seed = cfg.training.seed if seed is None else seed
    cfg.training.seed = seed
    suffix = f"_s{seed}" if split_seed is None else f"_s{seed}_split{split_seed}"
    cfg.training.output_dir += suffix
    cfg.training.log_dir += suffix
    name = (cfg.get("wandb") or {}).get("run_name")
    if name:
        cfg.wandb.run_name = name + (suffix.replace("_", "-") if "-" in name else suffix)
    if split_seed is not None:
        cfg.data.split_seed = split_seed
    return cfg
