"""Path 2 training data: the model writes the desk's habit, then the people.

Put this file in streams/train_it/ inside the kit and run from the kit folder:
    python streams/train_it/make_sft_habit.py --out sft_habit.jsonl

What it does
  1. Builds exactly the same question as the kit's make_sft.py (Maya's shortlist + 6 past plans).
  2. Works out each TRAIN desk's habit by testing the 5 habits against that desk's approved plans.
     This is only used to write the training answers. It is never used when the entry runs.
  3. Writes each example in chat format (system + user -> assistant), the same format the
     drafter uses when it calls the model, so training and testing look the same.

Answer the model learns to write:
    {"habit": "cheapest", "assigned": ["D001-P07", "D001-P11"]}
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from ctr.score import _problems, context_for, load_split, view  # noqa: E402

# ---------------------------------------------------------------- the 5 habits
def _rest(p, start):
    return (start - dt.datetime.fromisoformat(p["last_shift_end"])).total_seconds() / 3600

HABITS = {  # smaller sort key = picked first
    "fewest_hours": lambda t, p, s: context_for(t, p)["confirmed_hours"],
    "most_senior":  lambda t, p, s: -p["grade"],
    "cheapest":     lambda t, p, s: p["hourly_rate"],
    "most_rested":  lambda t, p, s: -_rest(p, s),
    "best_fit":     lambda t, p, s: -context_for(t, p)["task_fit"],
}

def _eligible(t, card):
    req = t["request"]
    role = next(r for r in card["roles"] if r["name"] == req["role"])
    s = dt.datetime.fromisoformat(req["shift_start"])
    return s, [p for p in t["roster"] if not _problems(card, role, p, s, req["shift_hours"], context_for(t, p))]

def _pick(t, ok, s, habit, n):
    key = lambda p: (HABITS[habit](t, p, s), -context_for(t, p)["task_fit"], p["person_id"])  # ties: best fit
    return sorted(p["person_id"] for p in sorted(ok, key=key)[:n])

def desk_habit(card, plans):
    """The habit that reproduces the most of this desk's approved plans (full human context)."""
    score = Counter()
    for x in plans:
        if x["answer"]["escalate"]:
            continue
        s, ok = _eligible(x, card)
        n = x["request"]["headcount"]
        for h in HABITS:
            if len(ok) >= n and _pick(x, ok, s, h, n) == sorted(x["answer"]["assigned"]):
                score[h] += 1
    return score.most_common(1)[0][0]

# ---------------------------------------------------------------- build the file
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", type=int, default=6, help="past approved plans in each question")
    ap.add_argument("--maya", default="full", choices=["off", "on", "full"])
    ap.add_argument("--out", default=str(ROOT / "sft_habit.jsonl"))
    a = ap.parse_args()

    os.environ["CTR_HISTORY"] = str(a.history)
    import baselines.maya_llm as M
    M.N_HIST = a.history

    tasks, cards, history = load_split(ROOT / "data", "train")   # TRAIN ONLY, never dev
    by_desk = {}
    for t in tasks:
        by_desk.setdefault(t["desk_id"], []).append(t)
    habit_of = {d: desk_habit(cards[d], history[d] + by_desk.get(d, [])) for d in cards}
    print("habit per train desk:", dict(Counter(habit_of.values())))

    seen = {d: [view(h, a.maya, keep_answer=True) for h in hs] for d, hs in history.items()}
    n = skipped = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for t in tasks:
            card, past = cards[t["desk_id"]], seen[t["desk_id"]]
            esc, ranked, pick = M.shortlist(view(t, a.maya), card)
            ids = {p["person_id"] for p in ranked}
            if esc or t["answer"]["escalate"] or not set(t["answer"]["assigned"]) <= ids:
                skipped += 1   # Maya handles these, or the answer needs context this setting hides
                continue
            question = M.build_prompt(view(t, a.maya), card, past, [], ranked, pick)
            answer = json.dumps({"habit": habit_of[t["desk_id"]], "assigned": sorted(t["answer"]["assigned"])})
            f.write(json.dumps({
                "prompt": [{"role": "system", "content": M.SYSTEM}, {"role": "user", "content": question}],
                "completion": [{"role": "assistant", "content": answer}],
            }) + "\n")
            n += 1
    print(f"wrote {n} examples to {a.out} ({skipped} skipped: Maya escalates them or this setting hides what they need)")


if __name__ == "__main__":
    main()
