"""Check the selected files locally. This does not run the model or score hidden requests."""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
KIT_HASH = "9ca664e9ed0324e2233e40a7abea85c46bc7421e8b8fdfd8c9f567c392964e00"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def row_ok(row):
    require(set(row) == {"task_id", "assigned", "approver", "escalate"}, "Wrong output fields")
    for k in ("task_id", "approver"):
        require(isinstance(row[k], str) and row[k].strip(), "Missing " + k)
    ids = row["assigned"]
    require(isinstance(ids, list) and all(isinstance(i, str) and i for i in ids)
            and len(set(ids)) == len(ids), "Invalid or repeated staff ID")
    require(type(row["escalate"]) is bool and row["escalate"] == (not ids), "Invalid escalation")


def selected():
    settings = read(ROOT / "run.json")
    compute = read(ROOT / "compute.json")
    require(settings["maya"] == "full" and settings["history"] == 6 and
            settings["adapter"] == "adapter/", "Unexpected serving settings")
    require(compute["model"] == settings["base_model"] and 0 < compute["params_b"] <= 9
            and compute["licence"] == "Apache-2.0", "Model metadata does not match")
    for k in ("train_gpu_hours", "eval_gpu_hours", "tokens_per_plan"):
        require(math.isfinite(compute[k]) and compute[k] > 0, f"Check {k}")
    cfg = read(ROOT / "adapter/adapter_config.json")
    require(cfg["base_model_name_or_path"] == settings["base_model"] and cfg["r"] == 16
            and cfg["peft_type"] == "LORA", "Wrong LoRA configuration")
    require(digest(ROOT / "adapter/adapter_model.safetensors") == compute["adapter_sha256"],
            "Incomplete or wrong adapter. Run git lfs pull if this is a clone.")
    return settings, compute


def check(final=False):
    index = read(ROOT / 'files.json')['files']
    for filename, expected in index.items():
        require(digest(ROOT / filename) == expected, 'File changed or missing: ' + filename)
    require(digest(ROOT / "kit.zip") == KIT_HASH, "Unexpected starter archive")
    with ZipFile(ROOT / "kit.zip") as z:
        for name in z.namelist():
            if name in {".gitignore", "LICENSE"}:
                continue
            f = ROOT / ("KIT_README.md" if name == "README.md" else name)
            require(f.read_bytes() == z.read(name), "Changed starter file " + str(f))
    settings, compute = selected()
    for f in ("README.md", "WRITEUP.md", "LICENSE", "NOTICE", "drafter.py", "predict_hidden.py",
              "colab_runner.py", "Qwen3_8B_Submission.ipynb"):
        require((ROOT / f).stat().st_size > 0, "Missing " + f)
    module, fn = settings["drafter"].split(":")
    require(callable(getattr(importlib.import_module(module), fn)), "No drafter")
    from ctr.score import summarise, load_split
    tasks, _, _ = load_split(ROOT / "data", "dev")
    wanted = [t["task_id"] for t in tasks]
    print(settings["base_model"], "| Saved ctr.run results")
    for mode, name in compute["scored_runs"].items():
        folder = ROOT / "runs" / name
        s, r = read(folder / "summary.json"), rows(folder / "rows.jsonl")
        require(s["split"] == "dev" and s["maya_arm"] == mode and s["run"] == name and
                s["drafter"] == settings["drafter"], "Unexpected run configuration")
        require([x["task_id"] for x in r] == wanted and len(r) == 240, "Incomplete dev rows")
        require(all(s[k] == v for k, v in summarise(r).items()), "Mismatch in " + name)
        print(f'{mode:4} {sum(x["first_pass"] for x in r)}/240')
    require(set(compute["scored_runs"]) == {"full", "on", "off"}, "Expected three modes")
    dst = ROOT / "predictions_hidden.jsonl"
    if final or dst.exists() or "hidden_pass" in compute:
        meta = compute.get("hidden_pass", {})
        require(meta.get("complete") and dst.is_file(), "Missing complete hidden pass")
        require(digest(dst) == meta["sha256"], "Output and compute log differ")
        out = rows(dst)
        for row in out:
            row_ok(row)
        require(len(out) == len({x["task_id"] for x in out}) == meta["tasks"] > 0,
                "Missing or duplicated requests")
        print(f"Verified {len(out)} unique prediction rows. Only organisers can score them.")
    print("Checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Require predictions and matching compute log.")
    check(parser.parse_args().final)
