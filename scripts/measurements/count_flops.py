import os, sys, json
import torch
from torch.utils.flop_counter import FlopCounterMode
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import load_config
from src.models.patch_selection import PatchSelection
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_resources import one_real_observation, guess_env

TASKS = [("configs/primary/method/pusht_method.yaml", "models/pusht_method_s42_best.pt"),
         ("configs/primary/method/blockpush_method.yaml", "models/blockpush_method_s42_best.pt"),
         ("configs/primary/method/cube_method.yaml", "checkpoints_cube_method_s42/best_success_rate.pt"),
         ("configs/primary/method/libero_method.yaml", "models/libero_method_s42_best.pt")]
def flops(fn):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        torch.manual_seed(0)
        fn()
    return fc.get_total_flops()

def count(model, obs, goal):
    total = flops(lambda: model.predict_action_chunk(obs, goal))
    enc_all = flops(lambda: (model.encode_obs(obs), model.encode_goal(goal)))
    imgs = obs.reshape(-1, *obs.shape[-3:])
    if goal is not None:
        imgs = torch.cat([imgs, goal.reshape(-1, *goal.shape[-3:])])
    dino = flops(lambda: model.dinov2.forward_patch_tokens(imgs))
    return total, {"encoder": dino, "select_pool": enc_all - dino, "denoiser": total - enc_all,
                   "images": int(imgs.shape[0])}

def main():
    torch.set_num_threads(8)
    out = {}
    for cfg_path, ck in TASKS:
        cfg = load_config(cfg_path); env = guess_env(cfg_path, cfg)
        model = PatchSelection(cfg).eval()
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=False)
        obs, goal, _ = one_real_observation(cfg, env, torch.device("cpu"), model.goal_conditioning)
        sel_total, sel_g = count(model, obs, goal)
        n = (cfg.data.image_size // cfg.data.patch_size) ** 2
        cfg_d = load_config(cfg_path); cfg_d.scorer.adaptive_k = False; cfg_d.scorer.top_k = n
        dense = PatchSelection(cfg_d).eval(); dense.load_state_dict(model.state_dict(), strict=False)
        den_total, den_g = count(dense, obs, goal)
        out[env] = {"selected": sel_total, "dense": den_total, "selected_groups": sel_g, "dense_groups": den_g,
                    "steps": cfg.diffusion.num_inference_steps, "views": cfg.data.num_views}
        G = lambda x: f"{x/1e9:8.3f}"
        print(f"{env:10s} selected {G(sel_total)} GFLOPs | dense {G(den_total)} GFLOPs | "
              f"diff {100*(den_total-sel_total)/den_total:5.2f}%")
        for g in ("encoder", "select_pool", "denoiser"):
            print(f"   {g:12s} sel {G(sel_g[g])}  dense {G(den_g[g])}")
        print(f"   images per call {sel_g['images']}, denoising steps {cfg.diffusion.num_inference_steps}")
    out_p = "results/primary/resources/flops.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    main()
