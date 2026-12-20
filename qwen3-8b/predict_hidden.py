"""Make one first-pass prediction per request. The server must already have the selected LoRA."""
import argparse
import importlib
import json
import os
import time
from pathlib import Path
from verify import ROOT, digest, require, row_ok, rows, selected


def load_inputs(folder):
    from ctr.score import load_split
    tasks, cards, history = load_split(folder, "hidden")
    ids = [t["task_id"] for t in tasks]
    require(ids and len(ids) == len(set(ids)), "Empty or duplicated task IDs")
    for t in tasks:
        d = t["desk_id"]
        require(not t.get("answer"), "Expected unlabelled tasks")
        require(d in cards and d in history, f"Missing card or history for {d}")
        require(all("assigned" in (h.get("answer") or {}) for h in history[d]),
                "Expected past approvals")
        require("people" in (t.get("maya") or {}) and "approver" in t["maya"],
                "Expected the full Maya context")
    return tasks, cards, history


def main(folder):
    settings, compute = selected()
    require(os.getenv("CTR_BASE_URL") and os.getenv("CTR_MODEL"), "Set the model endpoint and adapter alias")
    target = ROOT / "predictions_hidden.jsonl"
    private = ROOT / ".hidden-run"
    require(not private.exists() and not target.exists() and not compute.get("hidden_pass"),
            "This package already started a hidden pass. Do not rerun.")
    tasks, cards, history = load_inputs(folder)
    from ctr.score import view
    past = {d: [view(p, "full", keep_answer=True) for p in h] for d, h in history.items()}
    os.environ.update(CTR_HISTORY=str(settings["history"]), CTR_DRY="0", CTR_CONSTRAIN="0")
    mod, fn = settings["drafter"].split(":")
    draft = getattr(importlib.import_module(mod), fn)
    # Set the local lock immediately before the first hidden call.
    shared = os.environ.get("CTR_ONCE")
    if shared:
        with Path(shared).open("x", encoding="utf-8") as f:
            f.write(settings["base_model"])
    private.mkdir(exist_ok=False)
    partial = private / "predictions.partial"
    start = time.monotonic()
    with partial.open("x", encoding="utf-8") as f:
        for i, t in enumerate(tasks, 1):
            d = t["desk_id"]
            plan = draft(view(t, "full"), cards[d], past[d], [])
            row = {"task_id": t["task_id"], **plan}
            row_ok(row)
            if not row["escalate"]:
                require(len(row["assigned"]) == t["request"]["headcount"], "Wrong team size")
                require(set(row["assigned"]) <= {p["person_id"] for p in t["roster"]}, "Unknown person")
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} requests", flush=True)
    require([p["task_id"] for p in rows(partial)] == [t["task_id"] for t in tasks],
            "Prediction IDs do not match inputs")
    elapsed = time.monotonic() - start
    receipt = {"tasks":len(tasks), "sha256":digest(partial), "seconds":elapsed, "complete":True}
    (private / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    partial.rename(target)
    print("Predictions saved. No hidden scores are available.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    main(cli.parse_args().inputs)
