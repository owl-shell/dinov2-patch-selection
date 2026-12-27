"""CPU queue for the control evaluations."""
import glob, json, os, signal, subprocess, sys, threading, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
QDIR = "results/secondary/queue"
LOGDIR = "results/secondary/queue_logs"
PY = ".venv/bin/python"
LANES = ("fast", "slow")
lock = threading.Lock()
running = {}          # name -> Popen
stopping = False


def say(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def pending():
    jobs = []
    for p in glob.glob(os.path.join(QDIR, "*.json")):
        try:
            with open(p) as f:
                j = json.load(f)
        except Exception:
            continue
        n = j["name"]
        if os.path.exists(j["output_json"]) or os.path.exists(os.path.join(QDIR, n + ".failed")) or n in running:
            continue
        jobs.append(j)
    return sorted(jobs, key=lambda j: (j["priority"], j["name"]))


def take(lane):
    with lock:
        jobs = pending()
        own = [j for j in jobs if j["lane"] == lane]
        j = (own or jobs or [None])[0]
        if j is not None:
            running[j["name"]] = None
        return j


def lane_loop(lane):
    while not stopping:
        j = take(lane)
        if j is None:
            if os.path.exists(os.path.join(QDIR, "CLOSED")) and not pending() and not running:
                say(f"[{lane}] queue empty and CLOSED -> lane exits")
                return
            time.sleep(60)
            continue
        n = j["name"]
        log = os.path.join(LOGDIR, n + ".log")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        t0 = time.time()
        say(f"[{lane}] START {n}")
        with open(log, "w") as fh:
            proc = subprocess.Popen([PY, "-u", "scripts/evaluation/eval_controls.py"] + j["args"], stdout=fh,
                                    stderr=subprocess.STDOUT, env=env, start_new_session=True)
            with lock:
                running[n] = proc
            rc = proc.wait()
        with lock:
            running.pop(n, None)
        mins = (time.time() - t0) / 60
        if rc == 0 and os.path.exists(j["output_json"]):
            with open(j["output_json"]) as f:
                r = json.load(f)
            say(f"[{lane}] DONE  {n}  {r.get('metric')}={r.get('value')!r}  ({mins:.1f} min)")
        else:
            with open(log) as f:
                tail = f.read()[-1500:]
            with open(os.path.join(QDIR, n + ".failed"), "w") as f:
                f.write(f"rc={rc}\n{tail}")
            say(f"[{lane}] FAILED {n} rc={rc} ({mins:.1f} min), see {log}")


def on_term(sig, frame):
    global stopping
    stopping = True
    say(f"signal {sig}: stopping, terminating running evals")
    with lock:
        for n, p in running.items():
            if p is not None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
    sys.exit(1)


if __name__ == "__main__":
    os.makedirs(LOGDIR, exist_ok=True)
    with open("results/secondary/queue_runner.pid", "w") as f:
        f.write(str(os.getpid()))
    signal.signal(signal.SIGTERM, on_term)
    say(f"runner pid {os.getpid()}, lanes {LANES}, {len(pending())} pending jobs")
    ts = [threading.Thread(target=lane_loop, args=(l,), daemon=True) for l in LANES]
    for t in ts:
        t.start()
        time.sleep(5)
    for t in ts:
        t.join()
    say("all lanes finished")
