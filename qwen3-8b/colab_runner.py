"""Run one trained LoRA on Colab. Local logs stay in .work/."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from verify import ROOT, read, rows, digest, require

MODEL = 'Qwen/Qwen3-8B'
ZIP_NAME = 'Qwen3_8B_final.zip'
WORK = ROOT / '.work'
LOCK = ROOT.parent / '.stream1-started'
PACKAGES = ('vllm==0.18.0', 'transformers==4.57.3')


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def python_at(folder, args, env=None):
    subprocess.run([sys.executable, '-u', *args], cwd=folder, check=True, env=env)


def inputs_manifest():
    return read(ROOT / 'files.json')['files']


def check_code():
    require(read(ROOT / 'run.json')['base_model'] == MODEL, 'Wrong package for this model.')
    for name, expected in inputs_manifest().items():
        path = ROOT / name
        require(path.is_file() and digest(path) == expected, f'File changed or incomplete: {name}')
    python_at(ROOT, ['verify.py'])


def install():
    from importlib.metadata import PackageNotFoundError, version
    try:
        ok = shutil.which("vllm") and all(version(x.split("==")[0]) == x.split("==")[1] for x in PACKAGES)
    except PackageNotFoundError:
        ok = False
    if not ok:
        print("Installing vLLM for the separate inference process...", flush=True)
        python_at(ROOT, ["-m", "pip", "install", "--disable-pip-version-check", "--progress-bar",
                         "off", *PACKAGES])
    subprocess.run(["vllm", "--version"], check=True)


def gpu():
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Select an A100 GPU runtime in Colab.")
    info = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    card, size, free = [x.strip() for x in info.strip().split(",")]
    if int(size) < 21000 or int(free) < 0.91 * int(size):
        raise RuntimeError(f"{card}: select a free A100 before starting the run.")
    return card


@contextmanager
def server(folder):
    run = read(folder / "run.json")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    cmd = ["vllm", "serve", run["base_model"], "--host", "127.0.0.1", "--port", str(port),
           "--enable-lora", "--lora-modules", "mine=" + str(folder / "adapter"),
           "--max-lora-rank", "16", "--max-model-len", "2048",
           "--dtype", "bfloat16", "--gpu-memory-utilization", "0.90",
           "--max-num-seqs", "4", "--enforce-eager"]
    cmd += ["--generation-config", "vllm"]
    env = os.environ.copy()
    for k in ["VLLM_API_KEY", "CTR_API_KEY", "QWEN_DEV_LOG",
              "CTR_ONCE", "PYTHONPATH"]:
        env.pop(k, None)
    env.update(CUDA_VISIBLE_DEVICES="0", CTR_DRY="0", CTR_CONSTRAIN="0",
               CTR_BASE_URL=url, CTR_MODEL="mine", CTR_HISTORY=str(run["history"]))
    log = WORK / "vllm.log"
    print(f"Loading {run['base_model']} and its LoRA. Log: {log}", flush=True)
    with log.open("w") as out:
        child = subprocess.Popen(cmd, cwd=folder, env=env, start_new_session=True,
                                 stdout=out, stderr=subprocess.STDOUT)
    try:
        end = time.monotonic() + 1200
        while child.poll() is None and time.monotonic() < end:
            try:
                with urllib.request.urlopen(url + "/models", timeout=5) as reply:
                    models = {item["id"] for item in json.load(reply)["data"]}
                if "mine" in models:
                    break
            except (OSError, ValueError):
                pass
            time.sleep(3)
        else:
            raise RuntimeError("vLLM did not load the adapter.\n" + log.read_text(errors="replace")[-4000:])
        print("Ready. The selected LoRA is loaded.", flush=True)
        yield env
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            except ProcessLookupError:
                pass




def logging_env(folder, env):
    return dict(env, QWEN_DEV_LOG=str(folder / 'calls.jsonl'))


def usage(folder, count):
    first = {}
    for r in rows(folder / 'calls.jsonl'):
        if r['called']:
            first.setdefault(r['task_id'], (r['tokens'], r['fallback']))
    tokens = [v[0] for v in first.values()]
    avg = round(sum(tokens) / count, 2) if all(isinstance(t, int) and t > 0 for t in tokens) else None
    return dict(first_model_calls=len(first), first_fallbacks=sum(v[1] for v in first.values()),
                first_tokens_per_task=avg)


def dev(env, card, probe):
    run = read(ROOT / 'run.json')
    label = 'warmup' if probe else 'live-dev-full'
    log = Path(tempfile.mkdtemp(prefix=label+'-', dir=WORK))
    cmd = ['-m', 'ctr.run', '--split', 'dev', '--drafter', run['drafter'], '--gpu', card,
           '--name', label, '--maya', 'full']
    if probe:
        cmd.extend(['--limit', '1'])
    python_at(ROOT, cmd, logging_env(log, env))
    result = read(ROOT / 'runs' / label / 'summary.json')
    count = result['tasks']
    meta = usage(log, count)
    require(count == (1 if probe else 240) and meta['first_model_calls'] > meta['first_fallbacks'],
            'No usable model response. Check your model and the loaded LoRA.')
    if not probe:
        correct = round(result['right_first_time'] * count)
        print(f"Live dev full: {correct}/{count} first try. Saved: 240/240.")
        print('Model calls, first pass:', meta['first_model_calls'], '| fallbacks:', meta['first_fallbacks'])
        if correct < 240 - 4:
            print('Your live score differs by more than two points. Inspect the server before submitting.')
    return {**result, **meta}


def sessions():
    p = WORK / 'sessions.json'
    return read(p) if p.is_file() else []


def run_gpu(hidden=False):
    require(not LOCK.exists(), 'A hidden run has started on this machine. Use the export cell only.')
    check_code()
    if hidden:
        require(not (ROOT / 'predictions_hidden.jsonl').exists() and
                'hidden_pass' not in read(ROOT / 'compute.json') and not (ROOT / '.hidden-run').exists(),
                'This submission already has predictions. Do not repeat the hidden pass.')
        from predict_hidden import load_inputs
        for k in ('tasks', 'desks', 'history'):
            f = ROOT.parent / f'{k}_hidden.jsonl'
            require(f.is_file(), f'Upload {f.name} to /content.')
        tasks, _, _ = load_inputs(ROOT.parent)
        print('Input check passed. Hidden requests:', len(tasks))
    card = gpu()
    start = time.monotonic()
    record = dict(job='hidden' if hidden else 'dev', gpu=card, packages=list(PACKAGES), complete=False)
    try:
        with server(ROOT) as env:
            if hidden:
                print('Checking the model on one dev request before starting the hidden pass.')
                record['dev_probe'] = dev(env, card, True)
                log = Path(tempfile.mkdtemp(prefix='final-', dir=WORK))
                tracked = logging_env(log, env)
                tracked['CTR_ONCE'] = str(LOCK)
                python_at(ROOT, ['predict_hidden.py', '--inputs', str(ROOT.parent)], tracked)
                receipt = read(ROOT / '.hidden-run' / 'receipt.json')
                record.update(usage(log, receipt['tasks']))
                record['prediction_seconds'] = receipt['seconds']
            else:
                record['dev'] = dev(env, card, False)
            record['complete'] = True
    finally:
        record['gpu_hours'] = (time.monotonic() - start) / 3600
        save(WORK / 'sessions.json', sessions() + [record])
        print(f"Session: {record['gpu_hours']:.5f} GPU-hours including model startup and shutdown.")


def export():
    # Read existing predictions only. Repeating this function is safe.
    receipt_path = ROOT / '.hidden-run' / 'receipt.json'
    require(receipt_path.is_file(), 'No completed hidden pass in this session.')
    receipt = read(receipt_path)
    src = ROOT / 'predictions_hidden.jsonl'
    require(src.is_file() and digest(src) == receipt['sha256'], 'Incomplete or changed predictions.')
    records = sessions()
    require(records and records[-1]['job'] == 'hidden' and records[-1]['complete'],
            'The session log is incomplete. Keep this runtime and contact the organisers.')
    destination = ROOT.parent / ZIP_NAME
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        out = Path(folder)
        # The list excludes raw inputs, runtime files, temporary model replies and local paths.
        manifest = inputs_manifest()
        for rel, expected in manifest.items():
            p = ROOT / rel
            require(digest(p) == expected, 'Unexpected change: ' + rel)
            q = out / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
        shutil.copyfile(src, out / src.name)
        compute = read(out / 'compute.json')
        compute['eval_gpu_hours'] += sum(r['gpu_hours'] for r in records)
        compute['colab_sessions'] = records
        compute['hidden_pass'] = {**receipt, 'gpu':records[-1]['gpu']}
        avg = records[-1].get('first_tokens_per_task')
        if avg is not None:
            compute.update(tokens_per_plan=avg,
                           tokens_scope='Mean tokens per hidden task on its first pass including escalations. No labels are available.')
        else:
            compute['tokens_scope'] = 'Dev full mean per first pass. Usage unavailable on hidden.'
        save(out / 'compute.json', compute)
        for rel in ['compute.json', src.name]:
            manifest[rel] = digest(out / rel)
        save(out / 'files.json', {'files':manifest})
        python_at(out, ['verify.py', '--final'])
        partial = destination.with_suffix('.partial')
        with zipfile.ZipFile(partial, 'w') as z:
            for name in sorted(list(manifest) + ['files.json']):
                method = zipfile.ZIP_STORED if name.endswith(('.tgz','.zip','.safetensors')) else zipfile.ZIP_DEFLATED
                z.write(out / name, name, compress_type=method)
        with zipfile.ZipFile(partial) as z:
            require(z.testzip() is None, 'Download archive failed its integrity check.')
        partial.replace(destination)
    print(f'Ready for GitHub: {destination.name}. Only the organisers can score the predictions.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['setup','dev','hidden','export'])
    action = ap.parse_args().action
    WORK.mkdir(exist_ok=True)
    if action == 'setup':
        print(gpu())
        check_code()
        install()
        print('Ready for dev. The adapter is already trained.')
    elif action == 'export':
        export()
    else:
        run_gpu(action == 'hidden')
