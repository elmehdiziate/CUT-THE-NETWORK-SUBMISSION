"""One method end to end on one GPU: train, then score. Every step has a time limit; a failed step
is logged and the pipeline moves on, so one problem never stops the whole night.

    python pipeline.py <model> <gpu> <tag> <max_steps> <train_hours> <holdout_desks> <eval_limit>
Writes meta_<tag>.json (rows for the results table) and pipeline_<tag>.log.
"""
import json, os, subprocess, sys, time

MODEL, GPU, TAG, STEPS, HOURS, HOLD, LIMIT = sys.argv[1:8]
DRAFTER = os.environ.get("CTR_DRAFTER", "streams.train_it.hf_llm:draft")
TRAIN = os.environ.get("CTR_TRAIN_SCRIPT", "train.py")
OUT = f"adapter_{TAG}"
META = f"meta_{TAG}.json"
meta = []


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] [{TAG}] {msg}"
    print(line, flush=True)
    with open(f"pipeline_{TAG}.log", "a") as f:
        f.write(line + "\n")


def run(cmd, env, timeout_s, logfile):
    with open(logfile, "w") as f:
        try:
            return subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

# ---- 1. train
log(f"training {MODEL} on GPU {GPU}: up to {STEPS} steps / {HOURS} h")
t0 = time.time()
rc = run([sys.executable, TRAIN, "sft_lists.jsonl", MODEL, STEPS, HOURS, OUT], env0, float(HOURS) * 3600 + 2400, f"train_{TAG}.log")
trained = rc == 0 and os.path.exists(f"{OUT}/train_info.json")
log(f"training finished: exit {rc}, {(time.time() - t0) / 3600:.2f} h, adapter ok = {trained}")
if not trained:
    log("training log tail:\n" + open(f"train_{TAG}.log").read()[-2500:])

# ---- 2. score
label = f"Ours: {MODEL.split('/')[-1]} + LoRA, queues format"
jobs = []
if trained:
    jobs += [(f"{TAG}-val-full", label, "train", "full", OUT, HOLD),
             (f"{TAG}-dev-full", label, "dev", "full", OUT, ""),
             (f"{TAG}-dev-on", label, "dev", "on", OUT, ""),
             (f"{TAG}-dev-off", label, "dev", "off", OUT, "")]
jobs += [(f"{TAG}-zeroshot-dev-full", f"{MODEL.split('/')[-1]} untrained (zero-shot)", "dev", "full", "", "")]

for name, system, split, arm, adapter, desks in jobs:
    os.makedirs(f"runs/{name}", exist_ok=True)
    if os.path.exists(f"runs/{name}/usage.jsonl"):
        os.remove(f"runs/{name}/usage.jsonl")
    env = dict(env0, CTR_HF_BASE=MODEL, CTR_HF_ADAPTER=adapter, CTR_USAGE_LOG=f"runs/{name}/usage.jsonl", CTR_HISTORY="6")
    cmd = [sys.executable, "-m", "ctr.run", "--split", split, "--drafter", DRAFTER, "--name", name, "--maya", arm, "--gpu", "T4"]
    if desks:
        cmd += ["--desks", desks]
    if LIMIT != "0":
        cmd += ["--limit", LIMIT]
    t1 = time.time()
    rc = run(cmd, env, 2 * 3600, f"runs/{name}/stdout.log")
    if rc == 0:
        s = json.load(open(f"runs/{name}/summary.json"))
        log(f"{name}: right first time {s['right_first_time']:.1%}, mean rounds {s['mean_correction_rounds']:.2f} ({(time.time() - t1) / 60:.0f} min)")
        meta.append({"name": name, "system": system, "arm": arm,
                     "split_desks": "validation (6 held-out train desks)" if desks else split})
        json.dump(meta, open(META, "w"), indent=1)
    else:
        log(f"{name}: FAILED ({rc})\n" + open(f"runs/{name}/stdout.log").read()[-2000:])
log("pipeline done")
