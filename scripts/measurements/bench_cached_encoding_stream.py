import sys, os, time, subprocess, json, importlib, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.utils.config import load_config
from src.models.patch_selection import PatchSelection
from src.utils.ema import EMAModel
from src.training.train_libero import build_optimizer
sys.path.insert(0, "scripts/measurements"); from measure_resources import DATASETS, guess_env
cfg_path, tag = sys.argv[1], sys.argv[2]
cfg = load_config(cfg_path); env = guess_env(cfg_path, cfg)
bs = int(sys.argv[3]) if len(sys.argv) > 3 else cfg.training.batch_size
K, WARM, N = (int(x) for x in sys.argv[4:7]) if len(sys.argv) > 6 else (6, 10, 60)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
def gpu():
    if dev.type != "cuda": return "cpu"
    return subprocess.run(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
mod, cls = DATASETS[env]
ds = getattr(importlib.import_module(mod), cls)(zarr_path=cfg.data.zarr_path, image_size=cfg.data.image_size,
    action_horizon=cfg.data.action_horizon, action_dim=cfg.data.action_dim, split="train",
    train_val_split=cfg.data.train_val_split, seed=cfg.training.seed, obs_horizon=getattr(cfg.data, "obs_horizon", 1),
    augment=getattr(cfg.data, "augment", False),
    **({"num_goal_views": cfg.data.num_goal_views, "fixed_goal_per_task": cfg.data.fixed_goal_per_task,
        "shift_pad": getattr(cfg.data, "shift_pad", 0)} if env == "libero" else {}))
kw = {"collate_fn": importlib.import_module(mod).collate_fn} if env == "libero" else {}
loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, num_workers=cfg.data.num_workers, drop_last=True, **kw)
it = iter(loader); batches = [next(it) for _ in range(K)]
t = time.time()
for _ in range(20): next(it)
load_s = (time.time() - t) / 20
del it
if dev.type == "cuda": batches = [{k: v.pin_memory() for k, v in b.items()} for b in batches]

def fresh():
    torch.manual_seed(0)
    m = PatchSelection(cfg).to(dev); m.set_epoch(cfg.training.num_epochs - 1, cfg.training.num_epochs); m.train()
    return m, build_optimizer(m, cfg), EMAModel(m, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)

def fused(enc, att_fn, imgs):
    out = {}; ff = enc.backbone.forward_features
    def keep(x, *a, **k): out["f"] = ff(x, *a, **k); return out["f"]
    enc.backbone.forward_features = keep
    try:
        with torch.no_grad(): att = att_fn(imgs)
    finally:
        enc.backbone.forward_features = ff
    f = out["f"]
    return (f["x_norm_patchtokens"] if isinstance(f, dict) else f[:, getattr(enc.backbone, "num_prefix_tokens", 1):, :]), att

m0, _, _ = fresh(); e0 = m0.dinov2; lt, la = e0.forward_patch_tokens, e0.get_cls_attention_to_patches
static = []
for b in batches:
    toks, atts = [], []
    e0.forward_patch_tokens = lambda imgs: toks.append(lt(imgs).cpu()) or toks[-1].to(dev)
    e0.get_cls_attention_to_patches = lambda imgs, allow_grad=False: atts.append(la(imgs).cpu()) or atts[-1].to(dev)
    with torch.no_grad(): m0.compute_loss({k: v.to(dev) for k, v in b.items()})
    static.append(([x.pin_memory() if dev.type == "cuda" else x for x in toks], [x.pin_memory() if dev.type == "cuda" else x for x in atts]))
bank_fp, bank_img, bank_tok = [], [], []
if getattr(m0, "goal_conditioning", False):
    with torch.no_grad():
        for b in batches:
            for im in b["goal_image"].reshape(-1, *b["goal_image"].shape[-3:]).to(dev):
                fp = im[:, ::8, ::8].reshape(-1)
                hit = [j for j, f in enumerate(bank_fp) if torch.equal(f, fp)]
                if hit: assert torch.equal(bank_img[hit[0]], im), "fingerprint collision"; continue
                bank_fp.append(fp); bank_img.append(im); bank_tok.append(lt(im[None])[0])
    bank_fp, bank_tok = torch.stack(bank_fp), torch.stack(bank_tok); del bank_img
del m0, e0

def run(mode):
    model, opt, ema = fresh(); enc = model.dinov2
    live_tok, live_att = enc.forward_patch_tokens, enc.get_cls_attention_to_patches
    cur = {}
    if mode == "cached":
        enc.forward_patch_tokens = lambda imgs: cur["tok"].pop(0)
        enc.get_cls_attention_to_patches = lambda imgs, allow_grad=False: cur["att"].pop(0)
    elif mode == "stream":
        def tok(imgs):
            if imgs.shape[0] == cur["obs_n"]: return cur["tok"]
            fp = imgs[:, :, ::8, ::8].reshape(imgs.shape[0], -1)
            match = (fp[:, None, :] == bank_fp[None]).all(-1)
            assert bool((match.sum(1) == 1).all()), "goal not in bank"
            return bank_tok[match.float().argmax(1)]
        enc.forward_patch_tokens = tok
        enc.get_cls_attention_to_patches = lambda imgs, allow_grad=False: cur["att"]
    peak = [0]
    def step(i):
        b = {k: v.to(dev, non_blocking=True) for k, v in batches[i % K].items()}
        if mode == "cached":
            cur["tok"] = [x.to(dev, non_blocking=True) for x in static[i % K][0]]
            cur["att"] = [x.to(dev, non_blocking=True) for x in static[i % K][1]]
        elif mode == "stream":
            flat, _, _ = model._flatten_views(b["obs_image"])
            cur["tok"], cur["att"] = fused(enc, live_att, flat); cur["obs_n"] = flat.shape[0]
            peak[0] = max(peak[0], (cur["tok"].numel() + cur["att"].numel()) * 4)
        loss, _ = model.compute_loss(b)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm); opt.step(); ema.step(model)
        cur.pop("tok", None); cur.pop("att", None)
        return float(loss.detach())
    torch.manual_seed(1)
    losses = [step(i) for i in range(WARM)]
    sync(); t = time.time(); temps = []
    for i in range(N):
        losses.append(step(WARM + i))
        if i % 15 == 0: temps.append(gpu())
    sync(); step_s = (time.time() - t) / N
    w = {k: v.detach().float().cpu() for k, v in ema.averaged_model.state_dict().items() if "dinov2" not in k}
    del model, opt, ema
    if dev.type == "cuda": torch.cuda.empty_cache()
    return dict(step_s=step_s, losses=losses, ema=w, temps=temps, peak_feature_MB=peak[0] / 2**20)

R = {m: run(m) for m in ["live", "live_again", "stream", "cached"]}
ref = R["live"]
res = dict(task=env, device=str(dev), batch_size=bs, K=K, warm=WARM, timed_steps=N,
           steps_per_epoch=len(ds) // bs, epochs=cfg.training.num_epochs, loader_batch_s=load_s,
           goal_images_banked=int(len(bank_tok)) if len(bank_tok) else 0,
           goal_bank_MB=(bank_tok.numel() * 4 / 2**20) if len(bank_tok) else 0.0, modes={})
for m, r in R.items():
    res["modes"][m] = dict(step_s=r["step_s"], speedup_vs_live=ref["step_s"] / r["step_s"],
                           max_abs_loss_diff_vs_live=max(abs(a - b) for a, b in zip(r["losses"], ref["losses"])),
                           max_abs_ema_weight_diff_vs_live=max(float((r["ema"][k] - ref["ema"][k]).abs().max()) for k in r["ema"]),
                           first_loss=r["losses"][0], last_loss=r["losses"][-1],
                           peak_feature_MB=r["peak_feature_MB"], gpu=r["temps"])
print(json.dumps(res, indent=1), flush=True)
out_p = f"results/primary/cached_encoding/step_time_stream_{tag}.json"
os.makedirs(os.path.dirname(out_p), exist_ok=True)
with open(out_p, "w") as f:
    json.dump(res, f, indent=1)
