"""Paired CPU evaluation of a trained checkpoint under two hard-selection rules."""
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
    p.add_argument("--rule", required=True, choices=["trained", "adaptive"])
    p.add_argument("--T", type=float, default=None)
    p.add_argument("--k_min", type=int, default=8)
    p.add_argument("--k_max", type=int, default=160)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--chunks", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--mask_floor", type=float, default=None, help="EVAL_MASK_FLOOR; default keeps the trained 1e-6")
    p.add_argument("--output_json", required=True)
    a = p.parse_args()
    if a.rule == "adaptive" and a.T is None:
        p.error("--rule adaptive needs --T")

    base_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(a.threads),
                    MKL_NUM_THREADS=str(a.threads), PYTHONUNBUFFERED="1")
    for k in [k for k in base_env if k.startswith("EVAL_")]:
        base_env.pop(k)
    if a.rule == "adaptive":
        base_env.update(EVAL_ADAPTIVE_K="1", EVAL_ADAPTIVE_K_TEMPERATURE=str(a.T),
                        EVAL_ADAPTIVE_K_MIN=str(a.k_min), EVAL_ADAPTIVE_K_MAX=str(a.k_max))
    if a.mask_floor is not None:
        base_env["EVAL_MASK_FLOOR"] = str(a.mask_floor)
    os.makedirs(os.path.dirname(os.path.abspath(a.output_json)), exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"selrule_{a.task}_", dir=os.path.dirname(os.path.abspath(a.output_json)))
    t0 = time.time()
    per_ep = a.episodes // a.chunks

    if a.task == "pusht_random":
        out = os.path.join(work, "random.json")
        env = dict(base_env)
        run_chunks([[PY, "scripts/evaluation/eval_pusht_random_layouts.py", "--checkpoint", a.checkpoint, "--output_json", out,
                     "--num_episodes", str(a.episodes), "--procs", str(a.chunks), "--threads", str(a.threads)]],
                   [env], [os.path.join(work, "random.log")])
        with open(out) as f:
            r = json.load(f)
        summary = {"metric": "final_coverage_mean", "value": r["final_coverage_mean"],
                   "success_rate": r.get("success_rate"), "episodes": r["num_episodes"]}
    elif a.task == "libero":
        out_dir = os.path.join(work, "libero")
        env = dict(base_env, PYTHONPATH="third_party_sim_ref")
        run_chunks([[PY, "scripts/evaluation/eval_libero_cpu.py", "main", a.checkpoint, str(a.episodes // 10), "1", out_dir, "6"]],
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
                       "--num_episodes", str(per_ep), "--replan_every", "3", "--seed", str(42 + 1000 * c),
                       "--output_json", out]
            else:
                cmd = [PY, "scripts/evaluation/evaluate_blockpush_success_rate.py", "--checkpoint", a.checkpoint,
                       "--num_episodes", str(per_ep), "--replan_every", "1", "--seed", str(42 + 1000 * c),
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

    # budget used by the rule, read from the inference override banner
    result = {"task": a.task, "checkpoint": a.checkpoint, "rule": a.rule, "T": a.T, "mask_floor": a.mask_floor,
              "k_min": a.k_min if a.rule == "adaptive" else None, "k_max": a.k_max if a.rule == "adaptive" else None,
              "minutes": (time.time() - t0) / 60, "work_dir": work, **summary}
    with open(a.output_json, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "per_task"}))


if __name__ == "__main__":
    main()
