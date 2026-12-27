import argparse, os, sys, json, time, hashlib, importlib
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.utils.config import apply_seed, load_config

_ap = argparse.ArgumentParser()
_ap.add_argument("module")
_ap.add_argument("config")
_ap.add_argument("--seed", type=int, default=None)
_args = _ap.parse_args()
MODULE, CONFIG, SEED = _args.module, _args.config, _args.seed
mod = importlib.import_module(f"src.training.{MODULE}")
cfg = apply_seed(load_config(CONFIG), SEED)
MODE = os.environ.get("FEATURE_CACHE") or ("stream" if getattr(cfg.data, "augment", False) else "static")
assert MODE in ("static", "stream")
if MODE == "static":
    assert not getattr(cfg.data, "augment", False), "static cache with augmentation would change training"
TEACHER_NORM1 = bool(getattr(cfg.scorer, "teacher_norm1", False))
DS_NAME = {"train_pusht": "PushTZarrDataset", "train_blockpush": "BlockPushZarrDataset",
           "train_cube": "CubeZarrDataset", "train_libero": "LiberoGoalZarrDataset"}[MODULE]
os.makedirs(cfg.training.log_dir, exist_ok=True)
TIMING = {"mode": MODE, "module": MODULE, "config": CONFIG, "launch_time": time.time()}
print(f"[cache] mode={MODE} module={MODULE} config={CONFIG}", flush=True)


def fused_pass(enc, imgs):
    out = {}; ff = enc.backbone.forward_features
    def keep(x, *a, **k):
        out["f"] = ff(x, *a, **k); return out["f"]
    enc.backbone.forward_features = keep
    try:
        with torch.no_grad():
            att = enc.get_cls_attention_to_patches(imgs, allow_grad=False)
    finally:
        enc.backbone.forward_features = ff
    f = out["f"]
    tok = f["x_norm_patchtokens"] if isinstance(f, dict) else f[:, getattr(enc.backbone, "num_prefix_tokens", 1):, :]
    return tok, att


# ---- static cache
class FeatureStore:
    """rows = frame * V + view, V = cameras stored per zarr frame."""
    def __init__(self, ds):
        imgs = ds.images
        self.V = imgs.shape[1] if imgs.ndim == 5 else 1
        self.n_rows = imgs.shape[0] * self.V
        key = json.dumps([os.path.abspath(cfg.data.zarr_path), cfg.dinov2.model_name, int(cfg.data.image_size),
                          imgs.shape[0], self.V] + (["teacher_norm1"] if TEACHER_NORM1 else []))
        self.dir = os.path.join(os.environ.get("FEATURE_CACHE_ROOT", os.path.join(ROOT, "feature_cache")), f"{MODULE}_{hashlib.sha1(key.encode()).hexdigest()[:10]}")
        self.key = key
        self.tok = self.att = None

    def frames_of(self, ds, i):
        step = int(ds.valid_steps[i]); first = int(ds.episode_start_per_step[step])
        oh = getattr(ds, "obs_horizon", 1)
        return [max(step - h, first) for h in range(oh - 1, -1, -1)]

    def rows_of(self, ds, i):
        return [f * self.V + v for f in self.frames_of(ds, i) for v in range(self.V)]

    def build(self, ds, device):
        os.makedirs(self.dir, exist_ok=True)
        meta_p = os.path.join(self.dir, "meta.json")
        if os.path.exists(meta_p):
            with open(meta_p) as f:
                meta = json.load(f)
        else:
            meta = {"key": self.key, "filled": []}
        assert meta["key"] == self.key
        need = sorted({f for i in range(len(ds)) for f in self.frames_of(ds, i)} - set(meta["filled"]))
        tp, ap = os.path.join(self.dir, "tokens.npy"), os.path.join(self.dir, "att.npy")
        D = int(cfg.dinov2.embed_dim)
        if not os.path.exists(tp):
            np.lib.format.open_memmap(tp, mode="w+", dtype=np.float32, shape=(self.n_rows, 256, D)).flush()
            np.lib.format.open_memmap(ap, mode="w+", dtype=np.float32, shape=(self.n_rows, 256)).flush()
        t0 = time.time()
        if need:
            from src.models.dinov2_encoder import DinoV2Encoder
            enc = DinoV2Encoder(cfg.dinov2.model_name, D, trainable=False).to(device).eval()
            enc.teacher_apply_norm1 = TEACHER_NORM1
            tok = np.lib.format.open_memmap(tp, mode="r+"); att = np.lib.format.open_memmap(ap, mode="r+")
            B = max(1, 256 // self.V)
            V = self.V
            class Frames(torch.utils.data.Dataset):
                def __len__(s): return len(need)
                def __getitem__(s, j):
                    f = need[j]
                    return ds._load_multiview_image(f) if V > 1 else ds._load_image(ds.images, f)[None]
            fl = torch.utils.data.DataLoader(Frames(), batch_size=B, shuffle=False,
                                             num_workers=int(cfg.data.num_workers), collate_fn=torch.cat)
            for bi, x in enumerate(fl):
                fr = need[bi * B:bi * B + B]
                t, a = fused_pass(enc, x.to(device))
                r = [f * V + v for f in fr for v in range(V)]
                tok[r] = t.cpu().numpy(); att[r] = a.cpu().numpy()
                if bi % 50 == 0:
                    print(f"[cache] encoded {bi * B + len(fr)}/{len(need)} frames ({time.time() - t0:.0f}s)", flush=True)
            tok.flush(); att.flush(); del tok, att, enc
            meta["filled"] = sorted(set(meta["filled"]) | set(need))
            with open(meta_p, "w") as f:
                json.dump(meta, f)
            if device.type == "cuda": torch.cuda.empty_cache()
        TIMING.update(cache_dir=self.dir, cache_frames_encoded=len(need), cache_build_s=time.time() - t0,
                      cache_rows_total=self.n_rows)
        print(f"[cache] {len(need)} frames encoded in {time.time() - t0:.1f}s -> {self.dir}", flush=True)
        self.tp, self.ap = tp, ap

    def read(self, rows):
        if self.tok is None:
            self.tok = np.load(self.tp, mmap_mode="r"); self.att = np.load(self.ap, mmap_mode="r")
        return torch.from_numpy(np.ascontiguousarray(self.tok[rows])), torch.from_numpy(np.ascontiguousarray(self.att[rows]))


Base = getattr(mod, DS_NAME)
DEVICE = torch.device(cfg.training.device if torch.cuda.is_available() and cfg.training.device == "cuda" else "cpu")

if MODE == "static":
    class CachedDataset(Base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.store = None
            if kw.get("split", "train") == "train":
                self.store = FeatureStore(self); self.store.build(self, DEVICE)

        def __getitem__(self, i):
            item = super().__getitem__(i)
            if self.store is not None:
                item["cache_tok"], item["cache_att"] = self.store.read(self.store.rows_of(self, i))
            return item
    setattr(mod, DS_NAME, CachedDataset)

    _collate = mod.collate_fn
    def collate_fn(batch):
        out = _collate(batch)
        if "cache_tok" in batch[0]:
            out["cache_tok"] = torch.stack([b["cache_tok"] for b in batch])
            out["cache_att"] = torch.stack([b["cache_att"] for b in batch])
        return out
    mod.collate_fn = collate_fn

# ---- per-step DINOv2 override
_loss = mod.diffusion_bc_loss
GOAL_BANK = {"fp": None, "img": [], "tok": []}
STATS = {"steps": 0, "cached_steps": 0, "goal_bank": 0}

def goal_tokens(live_tok, imgs):
    fp = imgs[:, :, ::8, ::8].reshape(imgs.shape[0], -1)
    if GOAL_BANK["fp"] is not None:
        match = (fp[:, None, :] == GOAL_BANK["fp"][None]).all(-1)
        if bool((match.sum(1) == 1).all()):
            idx = match.float().argmax(1)
            if torch.equal(GOAL_BANK["img_t"][idx], imgs):
                return GOAL_BANK["tok_t"][idx]
    out = [None] * imgs.shape[0]
    for j in range(imgs.shape[0]):
        if GOAL_BANK["fp"] is not None:
            hit = (GOAL_BANK["fp"] == fp[j]).all(-1).nonzero().flatten().tolist()
            hit = [h for h in hit if torch.equal(GOAL_BANK["img"][h], imgs[j])]
            if hit:
                out[j] = GOAL_BANK["tok"][hit[0]]; continue
        t = live_tok(imgs[j:j + 1])[0]
        GOAL_BANK["fp"] = fp[j:j + 1].clone() if GOAL_BANK["fp"] is None else torch.cat([GOAL_BANK["fp"], fp[j:j + 1]])
        GOAL_BANK["img"].append(imgs[j].clone()); GOAL_BANK["tok"].append(t)
        STATS["goal_bank"] = len(GOAL_BANK["tok"])
        GOAL_BANK["img_t"], GOAL_BANK["tok_t"] = torch.stack(GOAL_BANK["img"]), torch.stack(GOAL_BANK["tok"])
        out[j] = t
    return torch.stack(out)

def diffusion_bc_loss(model, batch, *a, **kw):
    if not model.training:
        return _loss(model, batch, *a, **kw)
    enc = model.dinov2
    flat, _, _ = model._flatten_views(batch["obs_image"])
    if MODE == "static":
        tok = batch["cache_tok"].reshape(-1, *batch["cache_tok"].shape[2:])
        att = batch["cache_att"].reshape(-1, batch["cache_att"].shape[-1])
        assert tok.shape[0] == flat.shape[0], (tok.shape, flat.shape)
    else:
        tok, att = fused_pass(enc, flat)
    live_tok, live_att = enc.forward_patch_tokens, enc.get_cls_attention_to_patches
    n, ptr = flat.shape[0], flat.data_ptr()
    is_obs = lambda x: x.shape[0] == n and x.data_ptr() == ptr
    enc.forward_patch_tokens = lambda x: tok if is_obs(x) else goal_tokens(live_tok, x)
    enc.get_cls_attention_to_patches = lambda x, allow_grad=False: att if is_obs(x) else live_att(x, allow_grad)
    try:
        return _loss(model, batch, *a, **kw)
    finally:
        enc.forward_patch_tokens, enc.get_cls_attention_to_patches = live_tok, live_att
        STATS["steps"] += 1

mod.diffusion_bc_loss = diffusion_bc_loss
mod.save_release_checkpoint = lambda out, env, *a, **k: print(f"[cache] deploy to models/{env}.pt DISABLED (headline models untouched)")

def run():
    t0 = time.time()
    try:
        mod.main(CONFIG, SEED)
    finally:
        TIMING.update(total_wall_s=time.time() - t0, train_steps_overridden=STATS["steps"], goal_images_banked=STATS["goal_bank"])
        with open(os.path.join(cfg.training.log_dir, "cache_timing.json"), "w") as f:
            json.dump(TIMING, f, indent=1)
        print(f"[cache] done: {json.dumps(TIMING)}", flush=True)

if os.environ.get("CACHE_NO_MAIN") != "1":      # tests import the patched module without training
    run()
