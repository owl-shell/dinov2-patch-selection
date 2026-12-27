"""Job files for the control evaluations.

One job = one scripts/evaluation/eval_controls.py call, stored as results/secondary/queue/<job>.json and run by
scripts/evaluation/run_controls_queue.py. A job is done when its output file exists. Output folders:

  results/secondary/development_episodes  controls on the selected checkpoints of the primary method runs,
                                          and Cube pooling-only against the final Cube checkpoints (jobs dev_*)
  results/secondary/heldout_test          held-out test episodes, TEST_ARGS below (jobs test_*)
  results/secondary/perturbation          image disturbances on the held-out episodes (jobs perturb_*)

  controls_jobs.py make-a                        development episodes, primary method runs
  controls_jobs.py add-b <arm>_s<seed>           first, interrupted run of the Push-T controls
                                                 (not in this repository; repeated as ablation_pusht_*)
  controls_jobs.py add-c method|<seed>           Cube, development episodes
  controls_jobs.py make-test                     test set, primary method runs
                                                 (needs results/secondary/selection_statistics/val_mean_k.json)
  controls_jobs.py add-test-b <arm>_s<seed>      test set, one model of the interrupted run
  controls_jobs.py add-test-c <seed>             test set, the Cube pooling-only control
  controls_jobs.py add-model <name> <family> <checkpoint> paper|trained
                                                 test set, one retrained model (file <name>.json)
  controls_jobs.py add-model-fixed <name> <family> <checkpoint> <k>
                                                 the same at a fixed top-k (file <name>_fixed<k>.json)
  controls_jobs.py make-perturb pusht|cube_method|cube_pool|blockpush|libero
"""
import json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results/secondary")
QUEUE = os.path.join(OUT, "queue")

CKPT = {
    "pusht": {42: "models/pusht_method_s42_best.pt", 43: "models/pusht_method_s43_best.pt",
              44: "models/pusht_method_s44_best.pt"},
    "blockpush": {42: "models/blockpush_method_s42_best.pt", 43: "models/blockpush_method_s43_best.pt",
                  44: "models/blockpush_method_s44_best.pt"},
    "cube": {42: "checkpoints_cube_method_s42/best_success_rate.pt", 43: "models/cube_method_s43_best.pt",
             44: "models/cube_method_s44_best.pt"},
    "libero": {42: "models/libero_method_s42_best.pt", 43: "models/libero_method_s43_best.pt",
               44: "models/libero_method_s44_best.pt"},
}
# the paper's inference rule (Table 3)
RULE = {"pusht": ["--rule", "adaptive", "--T", "0.05", "--k_min", "8", "--k_max", "128"],
        "other": ["--rule", "adaptive", "--T", "0.1", "--k_min", "8", "--k_max", "160"]}
# variant -> (extra args, priority; lower runs first)
VARIANTS = {
    "adaptive_learned":       ([], 1),                                   # the method itself
    "adaptive_random_ones":   (["--select", "random", "--gate", "ones"], 2),
    "adaptive_teacher_ones":  (["--select", "teacher", "--gate", "ones"], 2),
    "adaptive_learned_ones":  (["--gate", "ones"], 2),
    "fixed256_ones":          (["FIXED", "256", "--gate", "ones"], 3),
    "fixed64":                (["FIXED", "64"], 4),
    "fixed128":               (["FIXED", "128"], 4),
    "fixed192":               (["FIXED", "192"], 4),
    "fixed256":               (["FIXED", "256"], 4),
}
LIBERO_HELDOUT = ["--libero_seed_base", "7", "--libero_threads", "4"]


def write_job(name, lane, priority, args, output_json):
    os.makedirs(QUEUE, exist_ok=True)
    p = os.path.join(QUEUE, name + ".json")
    if os.path.exists(p):
        return False
    with open(p, "w") as f:
        json.dump({"name": name, "lane": lane, "priority": priority, "args": args, "output_json": output_json,
                   "created": time.strftime("%F %T")}, f, indent=1)
    return True


def variant_args(task_family, extra):
    if extra and extra[0] == "FIXED":
        return ["--rule", "fixed", "--fixed_k", extra[1]] + extra[2:]
    return RULE["pusht" if task_family == "pusht" else "other"] + extra


def make_a():
    n = 0
    for task in ("pusht_random", "pusht_fixed", "cube", "blockpush", "libero"):
        fam = "pusht" if task.startswith("pusht") else task
        for seed in (42, 43, 44):
            for var, (extra, _) in VARIANTS.items():
                if var == "adaptive_learned" and not (task == "libero" or (seed == 42 and task in ("pusht_random", "cube"))):
                    continue
                if var == "adaptive_learned" and task != "libero":
                    prio = 0
                else:
                    prio = VARIANTS[var][1]
                stem = f"{task}_s{seed}_{var}"
                name = "dev_" + stem
                args = ["--task", task, "--checkpoint", CKPT[fam][seed]] + variant_args(fam, extra)
                if task == "libero":
                    args += LIBERO_HELDOUT
                out = os.path.join("results/secondary/development_episodes", stem + ".json")
                n += write_job(name, "slow" if task == "blockpush" else "fast", prio, args + ["--output_json", out], out)
    print(f"[jobs] experiment A: {n} new job files in {QUEUE}")


def add_b(arm_seed):
    arm, seed = arm_seed.rsplit("_s", 1)
    ckpt = f"checkpoints_ablation_pusht_interrupted_{arm}_s{seed}/epoch_99.pt"
    n = 0
    for task in ("pusht_random", "pusht_fixed"):
        rule = ["--rule", "trained"] if arm == "pool" else RULE["pusht"]
        stem = f"ablation_pusht_interrupted_{arm}_s{seed}_{task}"
        name = "dev_" + stem
        out = os.path.join("results/secondary/ablation_pusht_interrupted", stem + ".json")
        n += write_job(name, "fast", 0, ["--task", task, "--checkpoint", ckpt] + rule + ["--output_json", out], out)
    print(f"[jobs] experiment B {arm_seed}: {n} new job files")


CUBE_FINAL = {42: "checkpoints_cube_method_s42/epoch_199.pt", 43: "checkpoints_cube_method_s43/epoch_199.pt",
              44: "checkpoints_cube_method_s44/epoch_199.pt"}


def add_c(what):
    n = 0
    if what == "method":
        for s, ck in CUBE_FINAL.items():
            stem = f"cube_s{s}_final_adaptive_learned"
            name = "dev_" + stem
            out = os.path.join("results/secondary/development_episodes", stem + ".json")
            n += write_job(name, "fast", 5, ["--task", "cube", "--checkpoint", ck] + RULE["other"] + ["--output_json", out], out)
    else:
        s = int(what)
        stem = f"ablation_cube_pool_s{s}"
        name = "dev_" + stem
        out = os.path.join("results/secondary/development_episodes", stem + ".json")
        n += write_job(name, "fast", 0, ["--task", "cube", "--checkpoint", f"checkpoints_ablation_cube_pool_s{s}/epoch_199.pt",
                                         "--rule", "trained", "--output_json", out], out)
    print(f"[jobs] experiment C {what}: {n} new job files")


TEST_ARGS = {"pusht_random": ["--pusht_seed_base", "200000"],              # dev: 100000+i
             "cube": ["--env_seed_base", "500000"],                        # dev: 42+1000c (+ in-training 42..)
             "blockpush": ["--env_seed_base", "500000"],
             "libero": ["--libero_seed_base", "500", "--libero_threads", "4"]}  # dev: 7; training 42/43/44
FINAL = {"cube": CUBE_FINAL,
         "blockpush": {42: "checkpoints_blockpush_method_s42/epoch_199.pt", 43: "checkpoints_blockpush_method_s43/epoch_199.pt",
                       44: "checkpoints_blockpush_method_s44/epoch_199.pt"},
         "libero": {42: "checkpoints_libero_method_s42/epoch_99.pt", 43: "checkpoints_libero_method_s43/epoch_99.pt",
                    44: "checkpoints_libero_method_s44/epoch_99.pt"},
         # final-checkpoint scores for Push-T as well (epoch 399)
         "pusht_random": {42: "checkpoints_pusht_method_s42/epoch_399.pt", 43: "checkpoints_pusht_method_s43/epoch_399.pt",
                          44: "checkpoints_pusht_method_s44/epoch_399.pt"}}


def make_test():
    with open(os.path.join(OUT, "selection_statistics", "val_mean_k.json")) as f:
        vk = json.load(f)
    n = 0
    for task in ("pusht_random", "cube", "blockpush", "libero"):
        fam = "pusht" if task.startswith("pusht") else task
        lane = "slow" if task == "blockpush" else "fast"
        tst = TEST_ARGS[task]

        def job(stem, ck, rule_args):
            out = os.path.join("results/secondary/heldout_test", stem + ".json")
            return write_job("test_" + stem, lane, 6, ["--task", task, "--checkpoint", ck] + rule_args + tst + ["--output_json", out], out)

        for seed in (42, 43, 44):
            for var, (extra, _) in VARIANTS.items():
                n += job(f"{task}_s{seed}_{var}", CKPT[fam][seed], variant_args(fam, extra))
            cams = vk[fam][str(seed)]
            kpc = ",".join(str(cams[f"camera_{c}"]["k_round"]) for c in range(len([k for k in cams if k.startswith("camera_")])))
            n += job(f"{task}_s{seed}_fixedcam_valmean", CKPT[fam][seed], ["--rule", "fixedcam", "--fixed_k_per_camera", kpc])
            if task in FINAL:
                n += job(f"{task}_s{seed}_final_adaptive_learned", FINAL[task][seed], variant_args(fam, []))
            if task == "blockpush":
                n += job(f"{task}_s{seed}_adaptive_T0.05", CKPT[fam][seed],
                         ["--rule", "adaptive", "--T", "0.05", "--k_min", "8", "--k_max", "160"])
        if task == "pusht_random":
            n += job("pusht_random_s43split42_adaptive_learned", "models/pusht_method_s43_split42_best.pt",
                     variant_args("pusht", []))
    print(f"[jobs] test set: {n} new job files")


def add_test_b(arm_seed):
    arm, seed = arm_seed.rsplit("_s", 1)
    rule = ["--rule", "trained"] if arm == "pool" else RULE["pusht"]
    stem = f"ablation_pusht_interrupted_{arm}_s{seed}"
    name = "test_" + stem
    out = os.path.join("results/secondary/heldout_test", stem + ".json")
    n = write_job(name, "fast", 6, ["--task", "pusht_random", "--checkpoint", f"checkpoints_ablation_pusht_interrupted_{arm}_s{seed}/epoch_99.pt"]
                  + rule + TEST_ARGS["pusht_random"] + ["--output_json", out], out)
    print(f"[jobs] test set B {arm_seed}: {n} new job files")


def add_test_c(seed):
    stem = f"ablation_cube_pool_s{seed}"
    name = "test_" + stem
    out = os.path.join("results/secondary/heldout_test", stem + ".json")
    # priority 0: runs as soon as it is queued
    n = write_job(name, "fast", 0, ["--task", "cube", "--checkpoint", f"checkpoints_ablation_cube_pool_s{seed}/epoch_199.pt",
                                    "--rule", "trained"] + TEST_ARGS["cube"] + ["--output_json", out], out)
    print(f"[jobs] test set C s{seed}: {n} new job files")


PERTURB = {"brightness": ["0.6", "0.8", "1.3"], "noise": ["0.02", "0.05", "0.1"],
           "occlusion": ["0.05", "0.1", "0.2"], "distractor": ["2", "4", "8"]}


def make_perturb(part):
    n = 0
    if part == "pusht":
        # the ablation_pusht_* runs: method and pooling-only, all three seeds
        task, fam, arms = "pusht_random", "pusht", {
            "method": (lambda s: f"checkpoints_ablation_pusht_method_s{s}/epoch_99.pt", RULE["pusht"]),
            "pool": (lambda s: f"checkpoints_ablation_pusht_pool_s{s}/epoch_99.pt", ["--rule", "trained"])}
    elif part == "cube_method":
        def cube_method_ck(s):
            r = f"checkpoints_ablation_cube_method_s{s}/epoch_199.pt"
            return r if os.path.exists(r) else CUBE_FINAL[s]
        task, fam, arms = "cube", "cube", {"method_final": (cube_method_ck, RULE["other"])}
    elif part == "cube_pool":
        task, fam, arms = "cube", "cube", {"pool": (lambda s: f"checkpoints_ablation_cube_pool_s{s}/epoch_199.pt", ["--rule", "trained"])}
    elif part in ("blockpush", "libero"):
        task, fam, arms = part, part, {"method": (lambda s: CKPT[part][s], RULE["other"])}
    else:
        sys.exit(f"unknown part {part}")
    kinds = PERTURB if part in ("pusht", "cube_method", "cube_pool") else {k: v for k, v in PERTURB.items() if k != "distractor"}
    lane = "slow" if task == "blockpush" else "fast"
    for arm, (ck, rule) in arms.items():
        for s in (42, 43, 44):
            if not os.path.exists(ck(s)):
                print(f"[jobs] skip {part} {arm} s{s}: {ck(s)} missing"); continue
            for kind, levels in kinds.items():
                for lv in levels:
                    stem = {"pusht": f"ablation_pusht_{arm}", "cube_method": "ablation_cube_method",
                            "cube_pool": "ablation_cube_pool", "blockpush": "blockpush", "libero": "libero"}[part]
                    stem += f"_s{s}_{kind}{lv}"
                    out = os.path.join("results/secondary/perturbation", stem + ".json")
                    n += write_job("perturb_" + stem, lane, 7, ["--task", task, "--checkpoint", ck(s)] + rule + TEST_ARGS[task]
                                   + ["--perturb", f"{kind}:{lv}", "--output_json", out], out)
    print(f"[jobs] perturbation {part}: {n} new job files")


# ---- retrained models (ablation_pusht_*, ablation_cube_*, ablation_blockpush_*, ablation_libero_*)
def add_model(name, fam, ckpt, rulekind):
    task = {"pusht": "pusht_random", "cube": "cube", "blockpush": "blockpush", "libero": "libero"}[fam]
    rule = ["--rule", "trained"] if rulekind == "trained" else (RULE["pusht"] if fam == "pusht" else RULE["other"])
    jname = f"test_{name}"
    out = os.path.join("results/secondary/heldout_test", name + ".json")
    n = write_job(jname, "slow" if fam == "blockpush" else "fast", 0,      # new models: evaluate as soon as they arrive
                  ["--task", task, "--checkpoint", ckpt] + rule + TEST_ARGS[task] + ["--output_json", out], out)
    print(f"[jobs] test set, model {name}: {n} new job files")


def add_model_fixed(name, fam, ckpt, k):
    task = {"pusht": "pusht_random", "cube": "cube", "blockpush": "blockpush", "libero": "libero"}[fam]
    jname = f"test_{name}_fixed{int(k)}"
    out = os.path.join("results/secondary/heldout_test", f"{name}_fixed{int(k)}.json")
    n = write_job(jname, "slow" if fam == "blockpush" else "fast", 0,
                  ["--task", task, "--checkpoint", ckpt, "--rule", "fixed", "--fixed_k", str(int(k))]
                  + TEST_ARGS[task] + ["--output_json", out], out)
    print(f"[jobs] test set, model {name}, fixed k={int(k)}: {n} new job files")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "add-model":
        add_model(*sys.argv[2:6]); sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[1] == "add-model-fixed":
        add_model_fixed(*sys.argv[2:6]); sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[1] == "make-perturb":
        make_perturb(sys.argv[2]); sys.exit(0)
    if sys.argv[1] == "make-a":
        make_a()
    elif sys.argv[1] == "add-b":
        add_b(sys.argv[2])
    elif sys.argv[1] == "add-c":
        add_c(sys.argv[2])
    elif sys.argv[1] == "make-test":
        make_test()
    elif sys.argv[1] == "add-test-b":
        add_test_b(sys.argv[2])
    elif sys.argv[1] == "add-test-c":
        add_test_c(sys.argv[2])
    else:
        sys.exit(__doc__)
