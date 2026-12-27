import sys, os, time, subprocess, json, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.utils.config import load_config
from src.models.patch_selection import PatchSelection
from src.utils.ema import EMAModel
from src.training.train_libero import build_optimizer
sys.path.insert(0, "scripts/measurements"); from measure_resources import DATASETS, guess_env
import importlib
cfg_path, tag = sys.argv[1], sys.argv[2]
K, WARM, N = 6, 10, 60
dev = torch.device("cuda")
def gpu():
    q = subprocess.run(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return q
cfg = load_config(cfg_path); env = guess_env(cfg_path, cfg)
mod, cls = DATASETS[env]
ds = getattr(importlib.import_module(mod), cls)(zarr_path=cfg.data.zarr_path, image_size=cfg.data.image_size,
    action_horizon=cfg.data.action_horizon, action_dim=cfg.data.action_dim, split="train",
    train_val_split=cfg.data.train_val_split, seed=cfg.training.seed, obs_horizon=getattr(cfg.data, "obs_horizon", 1),
    augment=getattr(cfg.data, "augment", False))
bs = cfg.training.batch_size; steps_per_epoch = len(ds) // bs
loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, num_workers=cfg.data.num_workers, drop_last=True)
it = iter(loader); batches = [next(it) for _ in range(K)]
t = time.time(); nl = 0
for _ in range(20): next(it); nl += 1
load_s = (time.time() - t) / nl
del it
batches = [{k: v.pin_memory() for k, v in b.items()} for b in batches]

model = PatchSelection(cfg).to(dev); model.set_epoch(cfg.training.num_epochs - 1, cfg.training.num_epochs); model.train()
opt = build_optimizer(model, cfg)
ema = EMAModel(model, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)
enc = model.dinov2
live_tok, live_att = enc.forward_patch_tokens, enc.get_cls_attention_to_patches

cache = []; n_img = 0; torch.cuda.synchronize(); t = time.time()
with torch.no_grad():
    for b in batches:
        flat, _, _ = model._flatten_views(b["obs_image"].to(dev))
        cache.append((live_tok(flat).cpu().pin_memory(), live_att(flat).cpu().pin_memory())); n_img += flat.shape[0]
torch.cuda.synchronize(); pre_s_per_img = (time.time() - t) / n_img
cur = {}
def step(b, cached):
    b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    if cached:
        cur["tok"], cur["att"] = (x.to(dev, non_blocking=True) for x in cache[b["_i"]])
    loss = model.compute_loss(b); loss = loss[0] if isinstance(loss, tuple) else loss
    loss = loss["loss"] if isinstance(loss, dict) else loss
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm); opt.step(); ema.step(model)
    return loss
for i, b in enumerate(batches): b["_i"] = torch.tensor(i)
def run(cached):
    enc.forward_patch_tokens = (lambda imgs: cur["tok"]) if cached else live_tok
    enc.get_cls_attention_to_patches = (lambda imgs, allow_grad=False: cur["att"]) if cached else live_att
    for i in range(WARM): step(batches[i % K], cached)
    torch.cuda.synchronize(); t = time.time(); temps = []
    for i in range(N):
        step(batches[i % K], cached)
        if i % 15 == 0: temps.append(gpu())
    torch.cuda.synchronize(); return (time.time() - t) / N, temps
def loss_of(cached):
    enc.forward_patch_tokens = (lambda imgs: cur["tok"]) if cached else live_tok
    enc.get_cls_attention_to_patches = (lambda imgs, allow_grad=False: cur["att"]) if cached else live_att
    b = {k: v.to(dev) for k, v in batches[0].items()}; cur["tok"], cur["att"] = (x.to(dev) for x in cache[0])
    torch.manual_seed(0)
    with torch.no_grad():
        l = model.compute_loss(b); l = l[0] if isinstance(l, tuple) else l
        return float(l["loss"] if isinstance(l, dict) else l)
la, lb = loss_of(False), loss_of(True)
live_s, live_T = run(False)
cached_s, cached_T = run(True)
res = dict(task=env, batch_size=bs, steps_per_epoch=steps_per_epoch, epochs=cfg.training.num_epochs,
           live_step_s=live_s, cached_step_s=cached_s, loader_batch_s=load_s, precompute_s_per_img=pre_s_per_img,
           loss_live=la, loss_cached=lb, gpu_live=live_T, gpu_cached=cached_T)
print(json.dumps(res, indent=1), flush=True)
out_p = f"results/primary/cached_encoding/step_time_{tag}.json"
os.makedirs(os.path.dirname(out_p), exist_ok=True)
with open(out_p, "w") as f:
    json.dump(res, f, indent=1)
