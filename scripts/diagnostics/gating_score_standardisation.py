import sys, os, json, glob, numpy as np, torch, zarr
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.inference.policy_wrapper import PatchSelectionInference
torch.set_num_threads(24)
RUNS=[("Push-T","with","models/pusht_method_s42_best.pt","dataset/pusht_dataset.zarr"),
      ("Block Pushing","with","models/blockpush_method_s42_best.pt","dataset/block_push_dataset.zarr"),
      ("Cube","with","checkpoints_cube_method_s42/best_success_rate.pt","dataset/cube_dataset.zarr"),
      ("LIBERO-Goal","with","models/libero_method_s42_best.pt","dataset/libero_goal_official_224.zarr"),
      ("Block Pushing","without","checkpoints_blockpush_obsH1_prev/epoch_99.pt","dataset/block_push_dataset.zarr"),
      ("LIBERO-Goal","without","checkpoints_libero_floor110_noReg_prev/epoch_99.pt","dataset/libero_goal_official_224.zarr"),
      ("LIBERO-Goal","without","checkpoints_libero_1cam_epoch129_prev/epoch_99.pt","dataset/libero_goal_official_224.zarr")]
TAUS=[1.0,0.2,0.1,0.05]; N=200
out=[]
for name,kind,ck,zp in RUNS:
    try:
        pol=PatchSelectionInference(ck,device="cpu"); m=pol.model.eval()
    except Exception as e:
        print("LOAD FAIL",ck,repr(e)[:200]); continue
    norm=bool(getattr(m.cfg.scorer,"mask_normalize",False)); b=float(m.scorer.mask_bias.detach().reshape(-1)[0])
    z=zarr.open(zp,mode="r"); T=z["images"].shape[0]
    idx=np.sort(np.random.default_rng(0).choice(T,N,replace=False))
    S=[]
    with torch.no_grad():
        for i in range(0,N,25):
            imgs=[]
            for f in idx[i:i+25]:
                im=np.asarray(z["images"][int(f)]); im=im[0] if im.ndim==4 else im
                imgs.append(pol._preprocess_image(im))
            S.append(m.score_patches(torch.stack(imgs))[0].numpy())
    S=np.concatenate(S).reshape(N,-1)
    sd=S.std(1,ddof=1); mu=S.mean(1,keepdims=True)
    Z=(S-mu)/(sd[:,None]+1e-6)
    rec={"task":name,"trained":kind,"ckpt":ck,"norm_flag":norm,"bias":b,
         "raw_std_median":float(np.median(sd)),"raw_std_p5":float(np.percentile(sd,5)),"raw_std_p95":float(np.percentile(sd,95)),
         "raw_std_min":float(sd.min()),"raw_std_max":float(sd.max()),"raw_mean":float(mu.mean())}
    for t in TAUS:
        own = 1/(1+np.exp(-((Z if norm else S)-b)/t))           # the mask exactly as this model builds it
        cen = 1/(1+np.exp(-(S-mu)/t))                            # raw scores, centred per image, not scaled
        std_ = 1/(1+np.exp(-(Z-b)/t))                            # standardised with this model's bias
        amb=lambda M: float(((M>0.1)&(M<0.9)).mean())
        rec[f"tau{t}"]={"own_ambig":amb(own),"own_mean":float(own.mean()),"raw_centred_ambig":amb(cen),
                        "raw_arg_std":float(np.median(sd)/t),"std_ambig":amb(std_),"std_mean":float(std_.mean())}
    out.append(rec); print(json.dumps(rec)); sys.stdout.flush()
out_p = "results/primary/gating_diagnostics/score_standardisation.json"
os.makedirs(os.path.dirname(out_p), exist_ok=True)
with open(out_p, "w") as f:
    json.dump(out, f, indent=1)
