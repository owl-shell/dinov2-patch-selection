import os, sys, json, subprocess, time
os.environ["MUJOCO_GL"] = "osmesa"; os.environ["PYOPENGL_PLATFORM"] = "osmesa"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)
GOAL_PREDICATES = {
 "open_the_middle_drawer_of_the_cabinet": ["open", "wooden_cabinet_1_middle_region"],
 "open_the_top_drawer_and_put_the_bowl_inside": ["in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"],
 "push_the_plate_to_the_front_of_the_stove": ["on", "plate_1", "main_table_stove_front_region"],
 "put_the_bowl_on_the_plate": ["on", "akita_black_bowl_1", "plate_1"],
 "put_the_bowl_on_the_stove": ["on", "akita_black_bowl_1", "flat_stove_1_cook_region"],
 "put_the_bowl_on_top_of_the_cabinet": ["on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"],
 "put_the_cream_cheese_in_the_bowl": ["on", "cream_cheese_1", "akita_black_bowl_1"],
 "put_the_wine_bottle_on_the_rack": ["on", "wine_bottle_1", "wine_rack_1_top_region"],
 "put_the_wine_bottle_on_top_of_the_cabinet": ["on", "wine_bottle_1", "wooden_cabinet_1_top_side"],
 "turn_on_the_stove": ["turnon", "flat_stove_1"]}

def worker(ckpt, task_idx, n_eps, randomize, out_dir, video, seed_base=None):
    import numpy as np, torch, argparse
    from collections import deque
    torch.set_num_threads(int(os.environ.get("EVAL_THREADS", "4")))
    from src.inference.policy_wrapper import PatchSelectionInference
    from src.inference.libero_env_wrapper import LiberoRolloutEnv
    from src.utils.libero_tasks import BDDL_DIR, DEMOS_PER_TASK, TASKS
    from scripts.evaluation.evaluate_libero_success_rate import load_goal_image, load_init_state
    pol = PatchSelectionInference(ckpt, device="cpu"); cfg = pol.cfg
    if seed_base is None: seed_base = int(os.environ.get("SEED_BASE", cfg.training.seed))   # held-out layouts
    if os.environ.get("TOPK"):
        # patch budget override at eval time (hard top-k reads model.top_k)
        pol.model.top_k = int(os.environ["TOPK"]); cfg.scorer["top_k"] = pol.model.top_k
        print(f"[eval] TOPK override: {pol.model.top_k} patches", flush=True)
    if os.environ.get("SOFT_EVAL") == "1":
        cfg.scorer["soft_mask_at_eval"] = True; assert pol.model.cfg is cfg
        print(f"[eval] SOFT_EVAL: soft mask at tau={pol.model.current_temperature():.3f}", flush=True)
    task = TASKS[task_idx]; ec = cfg.env_eval
    zp = os.environ.get("GOAL_ZARR", ec.get("goal_zarr_path") or "dataset/libero_goal_official_224.zarr")
    a = argparse.Namespace(goal_image_path=None, goal_zarr_path=zp, goal_episode_idx=task_idx * DEMOS_PER_TASK,
                           num_goal_views=cfg.data.get("num_goal_views", 1) or 1)
    goal = load_goal_image(a); init_state = load_init_state(a)
    ncam = cfg.data.get("num_cameras", 1) or 1; oh = cfg.data.get("obs_horizon", 1) or 1
    flip = bool(int(os.environ["FLIP"])) if "FLIP" in os.environ else bool(ec.get("flip_images", False))
    env = LiberoRolloutEnv(bddl_file=os.path.join(BDDL_DIR, f"{task}.bddl"), robots=["Panda"],
        camera_names=["agentview", "robot0_eye_in_hand"][:ncam], image_size=cfg.data.image_size,
        max_episode_steps=int(os.environ.get("MAXSTEPS", "300")), init_state=init_state, randomize_init_state=bool(randomize),
        flip_vertical=flip, seed=seed_base + task_idx * 1000, action_dim=7)
    replan = int(os.environ.get("REPLAN", ec.get("replan_every", 3)))
    nsteps = int(os.environ["NSTEPS"]) if "NSTEPS" in os.environ else None
    prob = env.env.env
    eps = []
    for e in range(n_eps):
        obs = env.reset(); hist = deque([obs] * oh, maxlen=oh); chunk, ptr = None, 0
        if hasattr(pol, "begin_episode"): pol.begin_episode(obs)  # perturbation test only
        done_any = {}; frames = []; grip = []; t = 0; success = False
        while True:
            if chunk is None or ptr >= replan:
                po = np.stack(hist, 0).reshape(-1, *obs.shape[-3:]) if (oh > 1 or obs.ndim == 4) else obs
                chunk = pol.predict(po, goal, num_inference_steps=nsteps); ptr = 0
            act = chunk[ptr]; ptr += 1; grip.append(float(act[6]))
            obs, done, info = env.step(act); hist.append(obs); t += 1
            if video and (e == 0 or os.environ.get("SAVE_FAIL") == "1") and t % 2 == 0:
                frames.append(obs[0] if obs.ndim == 4 else obs)
            for k, p in GOAL_PREDICATES.items():
                if k not in done_any and prob._eval_predicate(p): done_any[k] = t
            if env.check_success(): success = True; break
            if done: break
        others = {k: v for k, v in done_any.items() if k != task}
        eps.append({"success": success, "steps": t, "other_tasks_completed": others,
                    "gripper_close_frac": float(np.mean(np.array(grip) > 0))})
        print(f"[{task}] ep{e} success={success} steps={t} others={list(others)}", flush=True)
        if video and frames and (e == 0 or (os.environ.get("SAVE_FAIL") == "1" and not success)):
            import imageio; imageio.mimsave(os.path.join(out_dir, f"{task}_ep{e}{'' if success else '_FAIL'}.mp4"), frames, fps=20)
    env.close()
    with open(os.path.join(out_dir, f"{task}.json"), "w") as f:
        json.dump({"task": task, "episodes": eps}, f, indent=1)

def main(ckpt, n_eps, randomize, out_dir, threads):
    os.makedirs(out_dir, exist_ok=True); procs = []; t0 = time.time()
    env = dict(os.environ, EVAL_THREADS=str(threads), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    task_ids = [int(x) for x in os.environ["TASK_IDS"].split(",")] if os.environ.get("TASK_IDS") else range(10)
    for ti in task_ids:
        log = open(os.path.join(out_dir, f"task{ti}.log"), "w")
        procs.append(subprocess.Popen([sys.executable, __file__, "worker", ckpt, str(ti), str(n_eps),
                                        str(randomize), out_dir, "1"], stdout=log, stderr=subprocess.STDOUT, env=env))
    for p in procs: p.wait()
    from src.utils.libero_tasks import TASKS
    tot_s = tot = wrong = nothing = 0; lines = []
    for task in TASKS:
        f = os.path.join(out_dir, f"{task}.json")
        if not os.path.exists(f): lines.append(f"  {task}: MISSING (see log)"); continue
        with open(f) as result_file:
            eps = json.load(result_file)["episodes"]
        s = sum(e["success"] for e in eps)
        w = sum((not e["success"]) and bool(e["other_tasks_completed"]) for e in eps)
        n0 = sum((not e["success"]) and not e["other_tasks_completed"] for e in eps)
        tot_s += s; tot += len(eps); wrong += w; nothing += n0
        oth = {}
        for e in eps:
            if not e["success"]:
                for k in e["other_tasks_completed"]: oth[k] = oth.get(k, 0) + 1
        lines.append(f"  {task:45s} {s}/{len(eps)}  wrong_task={w} nothing={n0}  {oth if oth else ''}")
    summary = {"ckpt": ckpt, "randomize": randomize, "successes": tot_s, "episodes": tot,
               "success_rate": tot_s / max(1, tot), "wrong_task": wrong, "nothing": nothing,
               "minutes": (time.time() - t0) / 60, "per_task": lines}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"=== {ckpt} randomize={randomize}  success {tot_s}/{tot} = {tot_s/max(1,tot):.1%}  "
          f"failures: wrong_task={wrong} nothing={nothing}  ({(time.time()-t0)/60:.1f} min)")
    print("\n".join(lines))

if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]))
    else:
        main(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 4)
