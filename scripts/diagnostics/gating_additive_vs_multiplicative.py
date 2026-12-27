import sys, os, json, numpy as np, torch, zarr
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
torch.set_num_threads(24)
RUNS = [("Push-T", "models/pusht_method_s42_best.pt", "dataset/pusht_dataset.zarr"),
        ("Block Pushing", "models/blockpush_method_s42_best.pt", "dataset/block_push_dataset.zarr"),
        ("Cube", "checkpoints_cube_method_s42/best_success_rate.pt", "dataset/cube_dataset.zarr"),
        ("LIBERO-Goal", "models/libero_method_s42_best.pt", "dataset/libero_goal_official_224.zarr")]
rel_img = lambda a, b: ((a - b).norm(dim=-1) / b.norm(dim=-1)) * 100
rel = lambda a, b: rel_img(a, b).mean().item()
pols = {}

def run(name, ck, zp, n, allcams):
    if ck not in pols: pols[ck] = PatchSelectionInference(ck, device="cpu")
    pol = pols[ck]; m = pol.model.eval(); agg = m.aggregation
    z = zarr.open(zp, mode="r"); T = z["images"].shape[0]
    idx = np.sort(np.random.default_rng(0).choice(T, n, replace=False))
    imgs = []
    for f in idx:
        im = np.asarray(z["images"][int(f)])
        views = (list(im) if allcams else [im[0]]) if im.ndim == 4 else [im]
        imgs += [pol._preprocess_image(v) for v in views]
    x = torch.stack(imgs); B = x.shape[0]
    with torch.no_grad():
        F = torch.cat([m.dinov2.forward_patch_tokens(x[i:i + 50]) for i in range(0, B, 50)])
        S = torch.cat([m.score_patches(x[i:i + 50])[0] for i in range(0, B, 50)]).reshape(B, -1)
        base = agg(F)[:, 0]
    rec = dict(task=name, ckpt=ck, frames=n, images=B, all_cameras=allcams, per_tau={})
    for tau in (1.0, 0.05):
        with torch.no_grad():
            M = m.build_mask(S, temperature=tau)
            Mr = M[:, torch.randperm(M.shape[1])]
            r = dict(change_mul=rel(agg(F * M[..., None])[:, 0], base), change_mul_random=rel(agg(F * Mr[..., None])[:, 0], base),
                     change_add=rel(agg(F, soft_mask=M)[:, 0], base), change_add_random=rel(agg(F, soft_mask=Mr)[:, 0], base),
                     mask_mean=M.mean().item())
        per_img = {}
        for path in ("mul", "add"):
            Mg = M.clone().requires_grad_(True)
            y = agg(F * Mg[..., None])[:, 0] if path == "mul" else agg(F, soft_mask=Mg)[:, 0]
            y.pow(2).sum().backward()
            r[f"grad_{path}"] = Mg.grad.abs().mean().item(); per_img[path] = Mg.grad.abs().mean(1)
        r["ratio_of_means"] = r["grad_add"] / r["grad_mul"]
        pr = per_img["add"] / per_img["mul"]
        r.update(ratio_median_per_img=pr.median().item(), ratio_mean_per_img=pr.mean().item(),
                 ratio_min_per_img=pr.min().item(), ratio_max_per_img=pr.max().item())
        rec["per_tau"][str(tau)] = r
    with torch.no_grad():
        top = torch.topk(S, 64, dim=1).indices; H = torch.zeros_like(S).scatter(1, top, 1.0)
        drop = agg(torch.gather(F, 1, top[..., None].expand(-1, -1, F.shape[-1])))[:, 0]
        rec["top64_vs_removal_mul"] = rel(agg(F * H[..., None])[:, 0], drop)
        rec["top64_vs_removal_add"] = rel(agg(F, soft_mask=H)[:, 0], drop)
    print(json.dumps(rec), flush=True)
    return rec

out = {}
for proto, n, allcams in (("A_50frames_cam0", 50, False), ("B_200frames_allcams", 200, True)):
    torch.manual_seed(0)
    out[proto] = [run(nm, ck, zp, n, allcams) for nm, ck, zp in RUNS]
out_p = "results/primary/gating_diagnostics/additive_vs_multiplicative.json"
os.makedirs(os.path.dirname(out_p), exist_ok=True)
with open(out_p, "w") as f:
    json.dump(out, f, indent=1)
