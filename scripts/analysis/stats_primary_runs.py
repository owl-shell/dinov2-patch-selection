"""Statistics from result files that already exist (no new runs)."""
import csv, glob, json, os, statistics as st
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
T975_DF2 = 4.302652729911275
RUNS = {  # task -> seed -> log dir of the primary method run
    "pusht (s43 = split42, as in Table 4)": {42: "logs_pusht_method_s42", 43: "logs_pusht_method_s43_split42", 44: "logs_pusht_method_s44"},
    "pusht (s43 = original split)": {42: "logs_pusht_method_s42", 43: "logs_pusht_method_s43", 44: "logs_pusht_method_s44"},
    "blockpush": {42: "logs_blockpush_method_s42", 43: "logs_blockpush_method_s43", 44: "logs_blockpush_method_s44"},
    "cube": {42: "logs_cube_method_s42", 43: "logs_cube_method_s43", 44: "logs_cube_method_s44"},
    "libero": {42: "logs_libero_method_s42", 43: "logs_libero_method_s43", 44: "logs_libero_method_s44"},
}
METRIC = {"pusht": "final_coverage_mean", "blockpush": "entered_mean", "cube": "entered_mean", "libero": "success_rate"}


def agg(xs):
    xs = [float(x) for x in xs]
    m = sum(xs) / len(xs)
    sd = st.stdev(xs) if len(xs) > 1 else float("nan")
    h = T975_DF2 * sd / len(xs) ** 0.5 if len(xs) == 3 else float("nan")
    return {"values": xs, "mean": m, "sd": sd, "t_ci95": [m - h, m + h]}


def history(logdir, metric):
    with open(os.path.join(logdir, "reward_history.csv")) as f:
        rows = list(csv.DictReader(f))
    per = [(int(r["epoch"]), float(r[metric])) for r in rows if r["epoch"] not in ("final", "") and r.get(metric) not in (None, "")]
    fin = [float(r[metric]) for r in rows if r["epoch"] == "final" and r.get(metric) not in (None, "")]
    allv = [v for _, v in per] + fin
    return {"n_periodic": len(per), "epochs": [e for e, _ in per], "periodic": [v for _, v in per],
            "final": fin[-1] if fin else None, "best_incl_final": max(allv),
            "last3_mean": sum(v for _, v in per[-3:]) / len(per[-3:]),
            "last5_mean": sum(v for _, v in per[-5:]) / len(per[-5:])}


def per_episode(result_json):
    with open(result_json) as f:
        r = json.load(f)
    w = r["work_dir"]
    task = r["task"]
    if task == "pusht_random":
        with open(os.path.join(w, "random.json")) as f:
            episodes = json.load(f)["episodes"]
        return [e["final_coverage"] for e in episodes]
    if task == "libero":
        out = []
        for f in sorted(glob.glob(os.path.join(w, "libero", "*.json"))):
            if f.endswith("summary.json"):
                continue
            with open(f) as result_file:
                episodes = json.load(result_file)["episodes"]
            out += [1.0 if e["success"] else 0.0 for e in episodes]
        return out
    key = "final_coverage" if task == "pusht_fixed" else "entered"
    out = []
    for chunk in sorted(glob.glob(os.path.join(w, "chunk*.json"))):
        with open(chunk) as f:
            episodes = json.load(f)["per_episode"]
        out.extend(float(e[key]) for e in episodes)
    return out


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float); rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    out = {"aggregation": "mean and sample SD (ddof=1) over seeds 42/43/44; t_ci95 = mean +- t(0.975,2)*SD/sqrt(3)"}
    # 1. histories
    hist = {}
    for name, seeds in RUNS.items():
        fam = name.split(" ")[0]
        hs = {s: history(d, METRIC[fam]) for s, d in seeds.items()}
        hist[name] = {"per_seed": hs, **{k: agg([hs[s][k] for s in seeds]) for k in ("best_incl_final", "final", "last3_mean", "last5_mean")}}
    out["periodic_history"] = hist
    # 2. selected checkpoints re-evaluated at the paper rule, with CIs
    paper = {"pusht_random": "best_adaptive_T0.05_kmax128", "pusht_fixed": "best_adaptive_T0.05_kmax128",
             "blockpush": "best_adaptive_T0.1_kmax160", "cube": "best_adaptive", "libero": "best_adaptive"}
    reeval = {}
    for task, suf in paper.items():
        per = {}
        for s in (42, 43, 44):
            f = f"results/primary/inference_rule_selection/{task}_s{s}_{suf}.json"
            with open(f) as result_file:
                r = json.load(result_file)
            x = per_episode(f)
            assert abs(sum(x) / len(x) - r["value"]) < 1e-9, (f, sum(x) / len(x), r["value"])
            per[s] = {"file": f, "value": r["value"], "episodes": len(x), "bootstrap_ci95": boot_ci(x)}
        reeval[task] = {"per_seed": per, **agg([per[s]["value"] for s in (42, 43, 44)])}
    out["selected_ckpt_reeval_paper_rule"] = reeval
    # 3. rule sensitivity (best checkpoints)
    sens = {}
    for task in ("pusht_random", "pusht_fixed", "blockpush", "cube", "libero"):
        rows = {}
        for f in sorted(glob.glob(f"results/primary/inference_rule_selection/{task}_s4[234]_best_*.json")):
            with open(f) as result_file:
                r = json.load(result_file)
            s = int(os.path.basename(f).split("_s")[1][:2])
            if r.get("mask_floor") not in (None,):
                continue
            key = "trained rule" if r["rule"] == "trained" else f"adaptive T={r['T']} k=[{r['k_min']},{r['k_max']}]"
            rows.setdefault(key, {})[s] = r["value"]
        sens[task] = {k: {"per_seed": v, **(agg([v[s] for s in sorted(v)]) if len(v) == 3 else {})} for k, v in rows.items()}
    out["rule_sensitivity_best_ckpt"] = sens
    os.makedirs("results/secondary/analysis", exist_ok=True)
    with open("results/secondary/analysis/stats_primary_runs.json", "w") as f:
        json.dump(out, f, indent=1)

    print("== 1. periodic-evaluation histories (paper's runs)")
    for name, h in hist.items():
        print(f"  {name}: n_periodic={[h['per_seed'][s]['n_periodic'] for s in (42, 43, 44)]}")
        for k in ("best_incl_final", "final", "last3_mean", "last5_mean"):
            a = h[k]; print(f"    {k:16s} {a['values']}  mean={a['mean']!r} sd={a['sd']!r} t_ci95={a['t_ci95']}")
    print("== 2. selected checkpoints, paper rule, 100 episodes per seed")
    for task, a in reeval.items():
        print(f"  {task:13s} mean={a['mean']!r} sd={a['sd']!r} t_ci95={a['t_ci95']}")
        for s in (42, 43, 44):
            p = a["per_seed"][s]; print(f"      s{s} {p['value']!r} boot95={p['bootstrap_ci95']}")
    print("== 3. rule sensitivity (best checkpoints)")
    for task, rows in sens.items():
        for k, v in rows.items():
            print(f"  {task:13s} {k:28s} {[v['per_seed'][s] for s in sorted(v['per_seed'])]} mean={v.get('mean')!r} sd={v.get('sd')!r}")


if __name__ == "__main__":
    main()
