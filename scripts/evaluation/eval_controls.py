import argparse, json, os, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PY = os.path.join(ROOT, ".venv/bin/python")
PY_CUBE = os.path.join(ROOT, ".venv_cube/bin/python")


def run_chunks(cmds, envs, logs):
    procs = []
    for cmd, env, log in zip(cmds, envs, logs):
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT))
    rc = [p.wait() for p in procs]
    if any(rc):
        raise RuntimeError(f"chunk failed, return codes {rc}; see {logs}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["pusht_fixed", "pusht_random", "cube", "blockpush", "libero"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--rule", required=True, choices=["trained", "adaptive", "fixed", "fixedcam"])
    p.add_argument("--T", type=float, default=None)
    p.add_argument("--k_min", type=int, default=8)
    p.add_argument("--k_max", type=int, default=160)
    p.add_argument("--fixed_k", type=int, default=None)
    p.add_argument("--fixed_k_per_camera", default=None, help="'a,b': fixed top-k per camera (rule fixedcam)")
    p.add_argument("--pusht_seed_base", type=int, default=100000, help="Push-T random layouts: seed base + episode")
    p.add_argument("--env_seed_base", type=int, default=42, help="Cube/BlockPush: chunk c uses seed base + 1000c")
    p.add_argument("--select", default="learned", choices=["learned", "random", "teacher"])
    p.add_argument("--gate", default="learned", choices=["learned", "ones"])
    p.add_argument("--select_seed", type=int, default=None, help="EVAL_SELECT_SEED; default EVAL_TORCH_SEED or 0")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--chunks", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--libero_seed_base", type=int, default=None)
    p.add_argument("--libero_threads", type=int, default=6)
    p.add_argument("--perturb", default=None, help="kind:level test-time perturbation (src/inference/perturb.py)")
    p.add_argument("--output_json", required=True)
    a = p.parse_args()
    if a.rule == "adaptive" and a.T is None:
        p.error("--rule adaptive needs --T")
    if a.rule == "fixed" and a.fixed_k is None:
        p.error("--rule fixed needs --fixed_k")
    if a.rule == "fixedcam" and not a.fixed_k_per_camera:
        p.error("--rule fixedcam needs --fixed_k_per_camera")

    base_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(a.threads),
                    MKL_NUM_THREADS=str(a.threads), PYTHONUNBUFFERED="1")
    for k in [k for k in base_env if k.startswith("EVAL_") or k == "SEED_BASE"]:
        base_env.pop(k)
    if a.rule == "adaptive":
        base_env.update(EVAL_ADAPTIVE_K="1", EVAL_ADAPTIVE_K_TEMPERATURE=str(a.T),
                        EVAL_ADAPTIVE_K_MIN=str(a.k_min), EVAL_ADAPTIVE_K_MAX=str(a.k_max))
    elif a.rule == "fixed":
        base_env.update(EVAL_ADAPTIVE_K="0", EVAL_TOP_K=str(a.fixed_k))
    elif a.rule == "fixedcam":
        base_env.update(EVAL_ADAPTIVE_K="0", EVAL_TOP_K_PER_CAMERA=a.fixed_k_per_camera)
    if a.select != "learned":
        base_env["EVAL_SELECT_MODE"] = a.select
        if a.select_seed is not None:
            base_env["EVAL_SELECT_SEED"] = str(a.select_seed)
    if a.gate != "learned":
        base_env["EVAL_GATE"] = a.gate
    if a.perturb:
        base_env["EVAL_PERTURB"] = a.perturb
    os.makedirs(os.path.dirname(os.path.abspath(a.output_json)), exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"ctrl_{a.task}_", dir=os.path.dirname(os.path.abspath(a.output_json)))
    t0 = time.time()
    per_ep = a.episodes // a.chunks

    if a.task == "pusht_random":
        out = os.path.join(work, "random.json")
        env = dict(base_env)
        run_chunks([[PY, "scripts/evaluation/eval_pusht_random_layouts.py", "--checkpoint", a.checkpoint, "--output_json", out,
                     "--num_episodes", str(a.episodes), "--procs", str(a.chunks), "--threads", str(a.threads)]
                    + ([] if a.pusht_seed_base == 100000 else ["--seed_base", str(a.pusht_seed_base)])],
                   [env], [os.path.join(work, "random.log")])
        with open(out) as f:
            r = json.load(f)
        summary = {"metric": "final_coverage_mean", "value": r["final_coverage_mean"],
                   "success_rate": r.get("success_rate"), "episodes": r["num_episodes"]}
    elif a.task == "libero":
        out_dir = os.path.join(work, "libero")
        env = dict(base_env, PYTHONPATH="third_party_sim_ref")
        if a.libero_seed_base is not None:
            env["SEED_BASE"] = str(a.libero_seed_base)
        run_chunks([[PY, "scripts/evaluation/eval_libero_cpu.py", "main", a.checkpoint, str(a.episodes // 10), "1", out_dir,
                     str(a.libero_threads)]],
                   [env], [os.path.join(work, "libero.log")])
        with open(os.path.join(out_dir, "summary.json")) as f:
            r = json.load(f)
        summary = {"metric": "success_rate", "value": r["success_rate"], "episodes": r["episodes"],
                   "wrong_task": r["wrong_task"], "nothing": r["nothing"], "per_task": r["per_task"]}
    else:
        cmds, envs, logs, outs = [], [], [], []
        for c in range(a.chunks):
            out = os.path.join(work, f"chunk{c}.json"); outs.append(out)
            env = dict(base_env, EVAL_TORCH_SEED=str(1000 + c))
            if a.task == "pusht_fixed":
                cmd = [PY, "scripts/evaluation/evaluate_pusht_success_rate.py", "--checkpoint", a.checkpoint,
                       "--goal_zarr_path", "dataset/pusht_dataset.zarr", "--goal_episode_idx", "0",
                       "--num_episodes", str(per_ep), "--replan_every", "5", "--output_json", out]
            elif a.task == "cube":
                cmd = [PY_CUBE, "scripts/evaluation/evaluate_cube_success_rate.py", "--checkpoint", a.checkpoint,
                       "--num_episodes", str(per_ep), "--replan_every", "3", "--seed", str(a.env_seed_base + 1000 * c),
                       "--output_json", out]
            else:
                cmd = [PY, "scripts/evaluation/evaluate_blockpush_success_rate.py", "--checkpoint", a.checkpoint,
                       "--num_episodes", str(per_ep), "--replan_every", "1", "--seed", str(a.env_seed_base + 1000 * c),
                       "--output_json", out]
            cmds.append(cmd); envs.append(env); logs.append(os.path.join(work, f"chunk{c}.log"))
        run_chunks(cmds, envs, logs)
        rs = []
        for output in outs:
            with open(output) as f:
                rs.append(json.load(f))
        eps = [e for r in rs for e in r["per_episode"]]
        if a.task == "pusht_fixed":
            vals = [e["final_coverage"] for e in eps]
            summary = {"metric": "final_coverage_mean", "value": sum(vals) / len(vals),
                       "success_rate": sum(bool(e.get("success")) for e in eps) / len(eps), "episodes": len(eps)}
        else:
            vals = [e["entered"] for e in eps]
            summary = {"metric": "entered_mean", "value": sum(vals) / len(vals),
                       "success_rate": sum(bool(e["success"]) for e in eps) / len(eps), "episodes": len(eps)}

    result = {"task": a.task, "checkpoint": a.checkpoint, "rule": a.rule, "T": a.T,
              "k_min": a.k_min if a.rule == "adaptive" else None, "k_max": a.k_max if a.rule == "adaptive" else None,
              "fixed_k": a.fixed_k if a.rule == "fixed" else None, "fixed_k_per_camera": a.fixed_k_per_camera,
              "pusht_seed_base": a.pusht_seed_base if a.task == "pusht_random" else None,
              "env_seed_base": a.env_seed_base if a.task in ("cube", "blockpush") else None,
              "perturb": a.perturb, "select": a.select, "gate": a.gate,
              "select_seed": a.select_seed, "threads": a.threads,
              "libero_seed_base": a.libero_seed_base if a.task == "libero" else None,
              "libero_threads": a.libero_threads if a.task == "libero" else None,
              "minutes": (time.time() - t0) / 60, "work_dir": work, **summary}
    with open(a.output_json, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "per_task"}))


if __name__ == "__main__":
    main()
