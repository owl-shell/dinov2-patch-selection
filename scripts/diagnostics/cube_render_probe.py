"""Why do two Cube evaluations of the same checkpoint differ?"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

ENV_KEYS = ("MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "PYOPENGL_PLATFORM", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "EVAL_TORCH_SEED", "EVAL_ADAPTIVE_K", "EVAL_ADAPTIVE_K_TEMPERATURE",
            "EVAL_ADAPTIVE_K_MIN", "EVAL_ADAPTIVE_K_MAX")


def h(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def qstate(u):
    return np.concatenate([np.asarray(u._data.qpos).ravel(), np.asarray(u._data.qvel).ravel()])


def run(a):
    os.chdir(ROOT)
    from src.inference.policy_wrapper import PatchSelectionInference
    t0 = time.time()
    policy = PatchSelectionInference(a.checkpoint, device="cpu")
    from src.inference.cube_env_wrapper import CubeRolloutEnv
    env = CubeRolloutEnv(image_size=policy.image_size, max_episode_steps=a.max_steps, seed=a.seed)
    obs_horizon = getattr(policy.cfg.data, "obs_horizon", 1)
    u = env.env.unwrapped
    raw = []

    def state():
        q = qstate(u)
        if a.states:
            raw[-1].append(q.copy())
        return h(q)

    episodes = []
    for ep in range(a.episodes):
        raw.append([])
        obs = env.reset()
        if hasattr(policy, "begin_episode"):
            policy.begin_episode(obs)
        history = deque([obs] * obs_horizon, maxlen=obs_horizon)
        rec = {"frame": [h(obs)], "state": [state()], "action": [], "chunk": [], "frame_sum": [int(obs.astype(np.int64).sum())]}
        chunk, ptr = None, 0
        while True:
            if chunk is None or ptr >= a.replan_every:
                pobs = np.stack(list(history), axis=0) if obs_horizon > 1 else obs
                chunk = policy.predict(pobs, None)
                rec["chunk"].append(h(np.asarray(chunk)))
                ptr = 0
            act = chunk[ptr]
            ptr += 1
            rec["action"].append(h(np.asarray(act)))
            obs, done, info = env.step(act)
            history.append(obs)
            rec["frame"].append(h(obs))
            rec["state"].append(state())
            rec["frame_sum"].append(int(obs.astype(np.int64).sum()))
            if done:
                break
        rec["metrics"] = env.get_episode_metrics()
        episodes.append(rec)
        print(f"episode {ep}: {len(rec['action'])} steps, {rec['metrics']}", flush=True)
    env.close()
    out = {"checkpoint": a.checkpoint, "seed": a.seed, "replan_every": a.replan_every, "obs_horizon": obs_horizon,
           "env": {k: os.environ.get(k) for k in ENV_KEYS}, "seconds": time.time() - t0, "episodes": episodes}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    if a.states:
        np.savez_compressed(a.states, **{f"episode{i}": np.stack(x) for i, x in enumerate(raw)})
    print("saved", a.out, flush=True)


def repeat(a):
    os.chdir(ROOT)
    from src.inference.cube_env_wrapper import CubeRolloutEnv
    env = CubeRolloutEnv(image_size=224, max_episode_steps=a.steps + 5, seed=a.seed)
    u = env.env.unwrapped
    sp = env.env.action_space
    rng = np.random.RandomState(0)
    obs = env.reset()
    rec = {"frame": [h(obs)], "state": [h(qstate(u))], "action": [], "chunk": [], "frame_sum": [int(obs.astype(np.int64).sum())],
           "within": []}
    act = np.zeros(sp.shape, dtype=np.float32)
    for t in range(a.steps):
        if t % 5 == 0:
            act = (rng.uniform(-1, 1, size=sp.shape) * 0.8).astype(np.float32)
        act_ = np.clip(act, sp.low, sp.high)
        rec["action"].append(h(act_))
        obs, done, info = env.step(act_)
        again = [np.clip(np.asarray(env.env.render()), 0, 255).astype(np.uint8) for _ in range(a.renders)]
        rec["frame"].append(h(obs))
        rec["state"].append(h(qstate(u)))
        rec["frame_sum"].append(int(obs.astype(np.int64).sum()))
        rec["within"].append({"distinct_images": len(set(h(x) for x in again)),
                              "max_values_differing": max(int((x != again[0]).sum()) for x in again),
                              "observation_equals_render": bool(h(obs) == h(again[0]))})
        if done:
            break
    rec["metrics"] = env.get_episode_metrics()
    env.close()
    w = rec["within"]
    out = {"seed": a.seed, "renders_per_state": a.renders, "env": {k: os.environ.get(k) for k in ENV_KEYS[:3]}, "episodes": [rec],
           "states_with_more_than_one_image": sum(x["distinct_images"] > 1 for x in w),
           "observation_equals_render": sum(x["observation_equals_render"] for x in w), "steps": len(w)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"{len(w)} steps; states with more than one image among {a.renders} renders: {out['states_with_more_than_one_image']}; "
          f"observation equal to a new render of its state in {out['observation_equals_render']} steps", flush=True)


def first_diff(x, y):
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def compare(a):
    runs = []
    for path in a.files:
        with open(path) as f:
            runs.append((os.path.basename(path), json.load(f)))
    ref_name, ref = runs[0]
    table = []
    print(f"reference: {ref_name}  {ref['env'].get('MUJOCO_GL')} device {ref['env'].get('MUJOCO_EGL_DEVICE_ID')} "
          f"threads {ref['env'].get('OMP_NUM_THREADS')}; entered per episode {[e['metrics']['entered'] for e in ref['episodes']]}")
    for name, d in runs[1:]:
        row = {"run": name, "backend": d["env"].get("MUJOCO_GL"), "device": d["env"].get("MUJOCO_EGL_DEVICE_ID"),
               "threads": d["env"].get("OMP_NUM_THREADS"), "episodes": []}
        for x, y in zip(ref["episodes"], d["episodes"]):
            n = min(len(x["frame"]), len(y["frame"]))
            same_state = [i for i in range(n) if x["state"][i] == y["state"][i]]
            render_only = [i for i in same_state if x["frame"][i] != y["frame"][i]]
            row["episodes"].append({
                "first_frame_diff": first_diff(x["frame"], y["frame"]), "first_state_diff": first_diff(x["state"], y["state"]),
                "first_action_diff": first_diff(x["action"], y["action"]),
                "frames_differing_at_equal_state": render_only,
                "frame_sum_differences": [y["frame_sum"][i] - x["frame_sum"][i] for i in render_only],
                "entered": y["metrics"]["entered"]})
        table.append(row)

        def txt(e):
            if e["first_frame_diff"] is None and e["first_state_diff"] is None and e["first_action_diff"] is None:
                return "identical"
            alone = e["frames_differing_at_equal_state"]
            return (f"frame@{e['first_frame_diff']} state@{e['first_state_diff']} action@{e['first_action_diff']}"
                    f" (renderer alone: {alone if len(alone) <= 10 else str(len(alone)) + ' frames'})")
        print(f"  {name}: " + " | ".join(txt(e) for e in row["episodes"]) + f"  entered {[e['entered'] for e in row['episodes']]}")
    same_actions = sum(all(e["first_action_diff"] is None for e in r_["episodes"]) for r_ in table)
    same_frames = sum(all(e["first_frame_diff"] is None for e in r_["episodes"]) for r_ in table)
    print(f"{len(table)} runs compared: {same_frames} with every frame equal to the reference, {same_actions} with every action equal")

    eps = [[d["episodes"][e] for _, d in runs] for e in range(min(len(d["episodes"]) for _, d in runs))]
    distinct, unstable = [], []
    for group in eps:
        distinct.append({k: len(set(tuple(x[k]) for x in group)) for k in ("frame", "state", "action")})
        found = {}
        for i in range(min(len(x["frame"]) for x in group)):
            by_state = {}
            for x in group:
                by_state.setdefault(x["state"][i], {}).setdefault(x["frame"][i], []).append(x["frame_sum"][i])
            for images in by_state.values():
                if len(images) > 1:
                    found[str(i)] = {"images": len(images), "runs_per_image": sorted((len(v) for v in images.values()), reverse=True),
                                     "frame_sums": sorted(v[0] for v in images.values())}
        unstable.append(found)
    for e, (dd, uu) in enumerate(zip(distinct, unstable)):
        print(f"episode {e}, {len(runs)} runs: {dd['frame']} frame sequences, {dd['state']} state sequences, {dd['action']} action "
              f"sequences; steps with more than one image for one state: "
              + (f"{len(uu)} steps" if len(uu) > 10 else
                 ", ".join(f"{i} ({'/'.join(str(n) for n in v['runs_per_image'])} runs)" for i, v in uu.items()) or "none"))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"reference": ref_name, "runs": table, "n_runs": len(runs),
                       "frames_per_episode": [min(len(x["frame"]) for x in group) for group in eps],
                       "distinct_sequences": distinct, "steps_with_several_images_for_one_state": unstable}, f, indent=1)
        print("saved", a.out)


def states(a):
    x, y = np.load(a.files[0]), np.load(a.files[1])
    out = {"files": [os.path.basename(f) for f in a.files], "episodes": []}
    for k in x.files:
        n = min(len(x[k]), len(y[k]))
        d = np.abs(x[k][:n] - y[k][:n])
        out["episodes"].append({"steps": int(n), "steps_that_differ": int((d.max(1) > 0).sum()),
                                "first_step_that_differs": int(np.argmax(d.max(1) > 0)) if d.max() > 0 else None,
                                "largest_abs_difference": float(d.max())})
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


def dataset(a):
    os.chdir(ROOT)
    import zarr
    from src.inference.cube_env_wrapper import CubeRolloutEnv
    z = zarr.open(a.zarr, mode="r")
    ends = np.asarray(z["episode_ends"])
    starts = np.concatenate([[0], ends[:-1]])[:a.demos]
    demo = np.stack([np.asarray(z["images"][int(s)]) for s in starts]).astype(np.int16)
    env = CubeRolloutEnv(image_size=224, max_episode_steps=10, seed=42)
    mine = np.stack([env.reset() for _ in range(a.resets)]).astype(np.int16)
    env.close()
    static = (demo.max(0) == demo.min(0)).all(-1) & (mine.max(0) == mine.min(0)).all(-1)
    equal = (demo[0] == mine[0]).all(-1)
    out = {"env": {k: os.environ.get(k) for k in ENV_KEYS[:3]}, "demonstration_first_frames": int(len(demo)), "resets": a.resets,
           "pixels": int(static.size), "static_pixels": int(static.sum()),
           "static_pixels_equal_to_the_demonstration": int((static & equal).sum()),
           "mean_abs_difference_on_static_pixels": float(np.abs(demo[0] - mine[0])[static].mean()),
           "reset_frames_sha1": [h(x.astype(np.uint8)) for x in mine]}
    print(json.dumps(out, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--replan_every", type=int, default=3)
    p.add_argument("--out", required=True)
    p.add_argument("--states", help="also save qpos and qvel of every step to this .npz")
    p = sub.add_parser("repeat")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--renders", type=int, default=10)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("files", nargs="+")
    p.add_argument("--out")
    p = sub.add_parser("states")
    p.add_argument("files", nargs=2)
    p.add_argument("--out")
    p = sub.add_parser("dataset")
    p.add_argument("--zarr", default="dataset/cube_dataset.zarr")
    p.add_argument("--demos", type=int, default=40)
    p.add_argument("--resets", type=int, default=4)
    p.add_argument("--out")
    a = ap.parse_args()
    {"run": run, "repeat": repeat, "compare": compare, "states": states, "dataset": dataset}[a.cmd](a)
