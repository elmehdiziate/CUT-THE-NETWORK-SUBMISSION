"""Write predictions for a split with no answers (the hidden test): first pass only, full human context.

    python streams/train_it/predict.py --data-dir hidden_inputs --split hidden \\
        --drafter streams.train_it.lists_llm:draft --out predictions_hidden.jsonl

It hands each task to the drafter exactly as ctr.run does on its first attempt: the task without its answer,
the desk card, the desk's past approved plans, and no reviewer notes. Reads tasks_<split>.jsonl,
desks_<split>.jsonl and history_<split>.jsonl from --data-dir.

Rehearsal: run it on dev (--data-dir data --split dev) and add --score to check the predictions with the
kit's own first-pass scorer. --score only works when the tasks carry answers, so it is never used on hidden.
"""
import argparse, importlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ctr.score import load_split, view, score_predictions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="hidden")
    ap.add_argument("--drafter", default="streams.train_it.lists_llm:draft")
    ap.add_argument("--maya", default="full", choices=["off", "on", "full"])
    ap.add_argument("--out", default="predictions_hidden.jsonl")
    ap.add_argument("--score", action="store_true", help="rehearsal only: score against answers in the files")
    a = ap.parse_args()

    mod, fn = a.drafter.split(":")
    drafter = getattr(importlib.import_module(mod), fn)
    tasks, cards, history = load_split(Path(a.data_dir), a.split)
    seen = {d: [view(h, a.maya, keep_answer=True) for h in hs] for d, hs in history.items()}
    preds, t0 = {}, time.time()
    with open(a.out, "w") as f:
        for i, t in enumerate(tasks, 1):
            plan = drafter(view(t, a.maya), cards[t["desk_id"]], seen.get(t["desk_id"], []), [])
            row = {"task_id": t["task_id"], "assigned": list(plan.get("assigned", [])),
                   "approver": plan.get("approver"), "escalate": bool(plan.get("escalate"))}
            preds[t["task_id"]] = row
            f.write(json.dumps(row) + "\n")
            if i % 25 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} tasks, {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {len(preds)} predictions to {a.out} in {(time.time() - t0) / 60:.1f} min "
          f"({(time.time() - t0) / max(1, len(preds)):.2f} s per task)")
    if a.score:
        rows, summary = score_predictions(tasks, cards, preds)
        print("rehearsal score (first pass):", json.dumps(summary))


if __name__ == "__main__":
    main()
