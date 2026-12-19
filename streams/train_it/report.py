"""Build the results table from runs/<name>/rows.jsonl (+ usage.jsonl when present).
    python streams/train_it/report.py runs_meta.json results
runs_meta.json: list of {"name", "label", "system", "split_desks", "arm"}
Writes results.md and results.csv.
"""
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
meta = json.load(open(sys.argv[1])); out = sys.argv[2]
cols = ["system", "tested on", "human context", "tasks", "right first time", "approved within 2 tries",
        "approved within 6 tries", "mean correction rounds", "prompt tokens per call", "model calls per task"]
table = []
for m in meta:
    d = ROOT / "runs" / m["name"]
    if not (d / "rows.jsonl").exists():
        continue
    rows = []
    for l in open(d / "rows.jsonl"):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            pass   # skip a damaged line instead of failing the whole table
    n = len(rows)
    if not n:
        continue
    rf = sum(r["rounds"] == 0 for r in rows) / n
    r2 = sum(r["resolved"] and r["rounds"] <= 1 for r in rows) / n
    r6 = sum(r["resolved"] for r in rows) / n
    mc = sum(r["rounds"] for r in rows) / n
    tok = calls = ""
    if (d / "usage.jsonl").exists():
        u = []
        for l in open(d / "usage.jsonl"):
            try: u.append(json.loads(l))
            except json.JSONDecodeError: pass
        if u and sum(x["prompt_tokens"] for x in u) > 0:
            tok = round(sum(x["prompt_tokens"] for x in u) / len(u))
            calls = round(len(u) / n, 2)
    table.append([m["system"], m["split_desks"], m["arm"], n, f"{rf:.1%}", f"{r2:.1%}", f"{r6:.1%}", f"{mc:.2f}", tok, calls])

with open(out + ".csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols); w.writerows(table)
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(map(str, r)) + " |" for r in table]
Path(out + ".md").write_text("\n".join(md) + "\n")
print("\n".join(md))
