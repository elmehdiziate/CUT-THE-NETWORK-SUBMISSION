"""Cut the Rework | score the saved Qwen3-8B LoRA on dev, using the original ctr.run.

Colab helper. It never trains a model. Restart the session first on an L4 or larger.
The embedded drafter is exported as a separate Python file for the kit.
"""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid
import zipfile

MODEL = "Qwen/Qwen3-8B"
KIT_HASH = "9ca664e9ed0324e2233e40a7abea85c46bc7421e8b8fdfd8c9f567c392964e00"
KIT_URL = "https://raw.githubusercontent.com/wolfmagdelinic-creator/cut-the-rework-kit/main/kit.zip"
PACKAGES = {"vllm": "0.18.0", "transformers": "4.57.3"}


def _write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _recover(root, name, work):
    # Use only the adapter and compute log. No training examples or prediction CSVs are read.
    needed = ["adapter/adapter_config.json", "adapter/adapter_model.safetensors", "compute.json"]
    for folder in (root / "results" / name, root / name):
        if all((folder / f).is_file() for f in needed):
            source = folder
            break
    else:
        archive = next((p for p in (root/"results"/(name+".zip"), root/(name+".zip"))
                        if p.is_file()), None)
        if archive is None:
            raise FileNotFoundError(f"Upload {name}.zip to {root} or restore the original results folder.")
        source = work / "restored"
        with zipfile.ZipFile(archive) as z:
            for filename in needed:
                dest = source / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(filename) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    adapter = source / "adapter"
    config = json.loads((adapter/"adapter_config.json").read_text())
    if (config.get("base_model_name_or_path") != MODEL or config.get("r") != 16
            or config.get("peft_type") != "LORA"):
        raise ValueError("Use the Qwen3-8B rank-16 LoRA saved by this notebook.")
    if not (adapter/"adapter_model.safetensors").stat().st_size:
        raise ValueError("The adapter weights file is empty.")
    compute = json.loads((source/"compute.json").read_text())
    if compute.get("model") != MODEL or compute.get("history") != 6:
        raise ValueError("The compute log does not match the Qwen3-8B run with history=6.")
    (work / "adapter").symlink_to(adapter.resolve(), target_is_directory=True)
    return adapter, compute


def _prepare(root, work):
    archive = root / "kit.zip"
    if archive.exists():
        raw = archive.read_bytes()
    else:
        with urllib.request.urlopen(KIT_URL, timeout=90) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != KIT_HASH:
        raise ValueError("kit.zip changed. Restore the exact original kit.zip used in training.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if name.startswith(("ctr/", "baselines/")) and name.endswith(".py"):
                z.extract(name, work)
        (work / "data").mkdir()
        with tarfile.open(fileobj=io.BytesIO(z.read("data.tgz")), mode="r:gz") as t:
            for part in ("tasks", "desks", "history"):
                name = f"data/{part}_dev.jsonl"
                with t.extractfile(name) as f:
                    (work / name).write_bytes(f.read())
    (work / "drafter.py").write_text(DRAFTER, encoding="utf-8")
    _write(work / "run.json", dict(base_model=MODEL, adapter="adapter/",
                                    drafter="drafter:draft", history=6, maya="full"))


def _gpu():
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Select a GPU runtime in Colab. An L4 or A100 is recommended.")
    query = ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"]
    name, total, free = [v.strip() for v in subprocess.check_output(query, text=True).strip().split(",")]
    if int(total) < 21000:
        raise RuntimeError(f"{name} has {total} MiB. Use an L4 or larger GPU to serve the BF16 base.")
    if int(free) < 0.91*int(total):
        raise RuntimeError("GPU still busy. Use Runtime > Restart session, then run only the dev cell.")
    return name


def _install():
    try:
        if all(version(key) == value for key, value in PACKAGES.items()) and shutil.which("vllm"):
            return
    except PackageNotFoundError:
        pass
    print("Installing vLLM for the scoring process. This may take a few minutes.", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
           "--progress-bar", "off", *[f"{k}=={v}" for k, v in PACKAGES.items()]]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:])
    if "conflict" in result.stdout.lower():
        print("pip reported a dependency conflict. Check the installation messages below.")
        print(result.stdout[-1800:])


@contextmanager
def _serve(work, adapter):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    cmd = ["vllm", "serve", MODEL, "--host", "127.0.0.1", "--port", str(port),
           "--enable-lora", "--lora-modules", "mine="+str(adapter.resolve()),
           "--max-lora-rank", "16", "--dtype", "bfloat16", "--max-model-len", "2048",
           "--max-num-seqs", "4", "--gpu-memory-utilization", "0.90", "--enforce-eager",
           "--generation-config", "vllm"]
    logfile = work / "vllm.log"
    env = os.environ.copy()
    env.pop("VLLM_API_KEY", None)
    env.pop("CTR_API_KEY", None)
    print(f"Starting vLLM with the trained adapter. Log: {logfile}", flush=True)
    with logfile.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    try:
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with urllib.request.urlopen(base + "/models", timeout=5) as f:
                    names = {m["id"] for m in json.load(f)["data"]}
                if "mine" in names:
                    break
                raise RuntimeError(f"Server ready but adapter 'mine' is missing. Served models: {names}")
            except (OSError, ValueError):
                time.sleep(3)
        else:
            raise RuntimeError("vLLM stopped or timed out.\n" + logfile.read_text(errors="replace")[-4000:])
        print("vLLM is ready. Adapter 'mine' is loaded.", flush=True)
        yield dict(env, CTR_BASE_URL=base, CTR_MODEL="mine", CTR_HISTORY="6", CTR_DRY="0")
    finally:
        # Only stop the server started by this function.
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass


def _score(work, env, args):
    if args[:2] != ["-m", "ctr.run"] or args[args.index("--split")+1] != "dev":
        raise ValueError("This helper only scores dev through python -m ctr.run.")
    name = args[args.index("--name")+1]
    if not name or not all(c.isalnum() or c in "_-" for c in name):
        raise ValueError("Use a simple run name.")
    folder = work / "runs" / name
    folder.mkdir(parents=True, exist_ok=False)
    log = folder / "attempts.jsonl"
    print("python " + " ".join(args), flush=True)
    proc = subprocess.run([sys.executable, *args], cwd=work, env=dict(env, QWEN_DEV_LOG=str(log)),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout, flush=True)
    if proc.returncode:
        raise RuntimeError("ctr.run failed. See the output above and " + str(work / "vllm.log"))
    report = json.loads((folder/"summary.json").read_text())
    attempts = [json.loads(line) for line in log.read_text().splitlines()]
    first = {}
    for row in attempts:
        first.setdefault(row["task_id"], row)
    if len(first) != report["tasks"]:
        raise RuntimeError("Missing first-pass decisions. Check the run before using its score.")
    calls = sum(r["called"] for r in first.values())
    fallbacks = sum(r["fallback"] for r in first.values())
    tokens = [r["tokens"] for r in first.values()]
    avg = round(sum(tokens)/len(tokens), 2) if tokens and None not in tokens else None
    meta = dict(first_calls=calls, first_fallbacks=fallbacks, first_tokens_per_plan=avg,
                total_attempts=len(attempts))
    _write(folder / "audit.json", meta)
    print(f"First try: {report['right_first_time']:.2%} | Model calls: {calls} | Maya fallbacks: {fallbacks}")
    if calls and calls == fallbacks:
        raise RuntimeError("All model replies were unusable. Inspect attempts.jsonl before reporting.")
    return {**report, **meta}


@contextmanager
def dev_session(run_id="qwen3-8b-sft-20261219-113615", root="/content"):
    """Start one server for all requested dev modes. Retain each run separately."""
    root = Path(root).resolve()
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]
    group = root / ("dev-" + run_id)
    work = group / stamp
    work.mkdir(parents=True, exist_ok=False)
    adapter, compute = _recover(root, run_id, work)
    gpu = _gpu()
    _prepare(root, work)
    print(f"GPU: {gpu}. Using {adapter}", flush=True)
    _install()
    results = []
    start = time.monotonic()
    try:
        with _serve(work, adapter) as env:
            def run(args):
                results.append(_score(work, env, args))
            yield run, gpu
    finally:
        measured = (time.monotonic() - start) / 3600
        _write(work/"session.json", dict(gpu=gpu, server_gpu_hours=measured, versions=PACKAGES,
                                          kit_sha256=KIT_HASH, inference_dtype="bfloat16",
                                          training_context="full", evaluations=results))
    previous = [json.loads(p.read_text()) for p in sorted(group.glob("*/session.json"))]
    compute["original_eval_gpu_hours"] = compute.get("eval_gpu_hours", 0)
    compute["eval_gpu_hours"] = compute["original_eval_gpu_hours"] + sum(x["server_gpu_hours"] for x in previous)
    compute["dev_sessions"] = previous
    for r in results:
        if r["maya_arm"] == "full" and r["tasks"] == 240 and r["first_tokens_per_plan"] is not None:
            compute["tokens_per_plan"] = r["first_tokens_per_plan"]
    _write(work / "compute.json", compute)
    archive = group / ("dev-" + stamp + ".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in [work/"drafter.py", work/"run.json", work/"compute.json", work/"session.json",
                     *sorted((work/"runs").rglob("*"))]:
            if path.is_file():
                z.write(path, path.relative_to(work))
        for name in ["adapter_config.json", "adapter_model.safetensors"]:
            z.write(adapter/name, "adapter/"+name, compress_type=zipfile.ZIP_STORED)
    print(f"Dev results and adapter saved: {archive}")


# Exported unchanged notebook functions and HTTP interface for ctr.run.
DRAFTER = r'''"""SFT team selection. Only past plans contain approvals. Only the model picks a letter."""
import json
import os
import random
import urllib.error
import urllib.request
from datetime import datetime

from ctr.score import context_for, view
from baselines.maya_llm import shortlist, _plan


columns = ("fewest hours", "highest grade", "lowest cost", "longest rest", "best fit")

def proposals(task, card):
    escalation, people, maya = shortlist(task, card)
    if escalation:
        return escalation, {}, []
    start = datetime.fromisoformat(task["request"]["shift_start"])
    values = {}
    for p in people:
        m = context_for(task, p)
        rest = (start - datetime.fromisoformat(p["last_shift_end"])).total_seconds()
        # Negative values put the highest grades and longest rest periods first.
        values[p["person_id"]] = (
            m["confirmed_hours"], -p["grade"], p["hourly_rate"], -rest, -m["task_fit"]
        )

    # Stable sorting preserves Maya's task-fit order when two values tie.
    teams = []
    for j in range(len(columns)):
        ordered = sorted(values, key=lambda pid: values[pid][j])
        teams.append(tuple(sorted(ordered[:len(maya)])))
    return None, {p["person_id"]: p for p in people}, teams


def past_matches(plans, card):
    records = []
    for plan in plans:
        _, _, teams = proposals(view(plan), card)
        approved = tuple(sorted(plan["answer"]["assigned"]))
        if teams and approved:
            hits = [int(team == approved) for team in teams]
            records.append((len(set(teams)), hits))

    # Put requests with more distinct proposals first.
    records.sort(key=lambda record: record[0], reverse=True)
    return [hits for _, hits in records]


def make_case(task, card, past, k, variant=0):
    assert "answer" not in task
    escalation, people, teams = proposals(task, card)
    if escalation:
        return {"escalation": escalation}

    matches = [sum(row[j] for row in past[:k]) for j in range(5)]
    options = list(dict.fromkeys(teams))
    random.Random(f"{task['task_id']}-{variant}").shuffle(options)
    choices = dict(zip("ABCDE", options))
    aliases = {pid: str(i) for i, pid in enumerate(sorted(people), 1)}
    lines = [f"Past approvals checked: {len(past[:k])}"]
    for letter, team in choices.items():
        support = [f"{columns[j]} {matches[j]}" for j in range(5) if teams[j] == team]
        members = ",".join(aliases[p] for p in team)
        lines.append(f"{letter} | team {members} | " + ", ".join(support))

    rule = ("Choose the team that fits this desk's past approvals. Each count shows how many "
            "past teams that ranking reproduced exactly. Duplicate teams share one letter. "
            "Reply with exactly one of the offered letters.")
    messages = [{"role":"system", "content":rule}, {"role":"user", "content":"\n".join(lines)}]
    return dict(messages=messages, choices=choices, people=people, maya=teams[4])


def make_plan(task, card, case):
    if "escalation" in case:
        return case["escalation"], False
    letter = case["reply"]
    team = case["choices"].get(letter, case["maya"])
    people = [case["people"][pid] for pid in team]
    return _plan(task, card, people), letter not in case["choices"]


def _ask(messages):
    """Get exactly one generated token using the same Qwen chat template as the SFT run."""
    url = os.environ["CTR_BASE_URL"].rstrip("/") + "/chat/completions"
    payload = {
        "model": os.environ["CTR_MODEL"], "messages": messages, "max_tokens": 1,
        "temperature": 0, "top_p": 1.0, "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Authorization": "Bearer " + os.getenv("CTR_API_KEY", "none"),
               "Content-Type": "application/json"}
    req = urllib.request.Request(url, json.dumps(payload).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as f:
            result = json.load(f)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Model server HTTP {error.code}: {error.read()[:500]!r}") from error
    message = result["choices"][0]["message"]
    if message.get("reasoning") or message.get("reasoning_content"):
        raise RuntimeError("Qwen thinking is still enabled. Check the chat template.")
    return (message.get("content") or "").strip(), (result.get("usage") or {}).get("total_tokens")


def draft(task, desk_card, desk_history, notes):
    """The first-pass policy has no separate revision strategy. Every call uses the same policy."""
    if "answer" in task:
        raise ValueError("The current task must be passed through ctr.score.view first.")
    records = past_matches(desk_history, desk_card)
    case = make_case(task, desk_card, records, int(os.getenv("CTR_HISTORY", "6")))
    tokens = 0
    if "choices" in case:
        case["reply"], tokens = _ask(case["messages"])
    plan, fallback = make_plan(task, desk_card, case)

    # Optional local audit log, never read by the drafter.
    if path := os.getenv("QWEN_DEV_LOG"):
        row = dict(task_id=task["task_id"], called="choices" in case, tokens=tokens,
                   fallback=fallback, letter=case.get("reply"), plan=plan)
        with open(path, "a", encoding="utf-8") as f:
            print(json.dumps(row), file=f)
    return plan
'''
