"""Path 2 drafter, rank format. Maya plus your model, with the shortlist shown as ranks.

Put in streams/train_it/ and score with:
    python -m ctr.run --split dev --drafter streams.train_it.rank_llm:draft --name rank-run

Maya (declared tools) still does the gates, escalation, the shortlist and the approver.
The shortlist is shown as each person's rank under 5 generic orderings, rows shuffled,
desk name and Maya's suggestion left out. The model reads the past plans, decides which
ordering this desk follows, and chooses the people itself.
If the answer is unusable, Maya's pick goes in.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random

import baselines.maya_llm as M
from ctr.score import context_for

N_HIST = int(os.environ.get("CTR_HISTORY", "6"))
DRY = os.environ.get("CTR_DRY") == "1"

def _rest(p, start):
    return (start - dt.datetime.fromisoformat(p["last_shift_end"])).total_seconds() / 3600

ORDERINGS = {  # smaller key = rank 1. Ties: higher task fit first, then person id.
    "fewest_hours": lambda t, p, s: context_for(t, p)["confirmed_hours"],
    "most_senior":  lambda t, p, s: -p["grade"],
    "cheapest":     lambda t, p, s: p["hourly_rate"],
    "most_rested":  lambda t, p, s: -_rest(p, s),
    "best_fit":     lambda t, p, s: -context_for(t, p)["task_fit"],
}
COLS = "person_id | " + " | ".join(ORDERINGS)

SYSTEM = (
    "You staff shifts for one desk. Every person on a shortlist is allowed to work. Each column gives a "
    "person's rank (1 = first in line) under one way of choosing: " + ", ".join(ORDERINGS) + ". "
    "The desk always chooses one way. Look at the past plans: find the column where the approved people "
    "are always ranks 1 to n. Then, in the new shortlist, choose the people ranked 1 to n in that column. "
    'Answer with JSON only: {"habit": "<column name>", "assigned": ["person_id", ...]} '
    "with exactly the number of people requested."
)

def _rows(task, ranked, seed):
    start = dt.datetime.fromisoformat(task["request"]["shift_start"])
    rank = {}
    for name, key in ORDERINGS.items():
        order = sorted(ranked, key=lambda p: (key(task, p, start), -context_for(task, p)["task_fit"], p["person_id"]))
        for i, p in enumerate(order, 1):
            rank.setdefault(p["person_id"], {})[name] = i
    people = [p["person_id"] for p in ranked]
    random.Random(seed).shuffle(people)
    return "\n".join([COLS] + [f"{pid} | " + " | ".join(str(rank[pid][n]) for n in ORDERINGS) for pid in people])

def _req(r):
    return f'{r["shift_hours"]} hours, headcount {r["headcount"]}'

def usable_history(card, history):
    out = []
    for h in history:
        ans = h.get("answer") or {}
        if ans.get("escalate") or not ans.get("assigned"):
            continue
        esc, h_ranked, _ = M.shortlist(h, card)
        if not esc:
            out.append((h, h_ranked))
    return out

def build_prompt(task, card, history, notes, ranked, n_hist=None, pick_hist=None):
    """pick_hist: optional list of (past_plan, ranked) to show; default = first n_hist usable past plans."""
    shown = pick_hist if pick_hist is not None else usable_history(card, history)[: (n_hist or N_HIST)]
    parts = []
    for h, h_ranked in shown:
        parts.append(f"PAST REQUEST: {_req(h['request'])}\nSHORTLIST:\n{_rows(h, h_ranked, h.get('task_id', ''))}\n"
                     f"DESK APPROVED: {json.dumps(sorted(h['answer']['assigned']))}")
    parts.append(f"NEW REQUEST: {_req(task['request'])}\nSHORTLIST:\n{_rows(task, ranked, task.get('task_id', ''))}")
    if notes:
        parts.append("YOUR LAST PLAN WAS SENT BACK. REVIEWER NOTES:\n- " + "\n- ".join(notes))
    parts.append("PLAN (JSON only):")
    return "\n\n".join(parts)

def draft(task, card, history, notes):
    esc, ranked, pick = M.shortlist(task, card)
    if esc:
        return esc
    if DRY:
        return M._plan(task, card, pick)
    from baselines.llm_drafter import _chat_with, parse
    reply = parse(_chat_with(SYSTEM, build_prompt(task, card, history, notes, ranked)))
    by_id = {p["person_id"]: p for p in ranked}
    ids = reply.get("assigned") if isinstance(reply, dict) else None
    if (isinstance(ids, list) and len(set(map(str, ids))) == task["request"]["headcount"]
            and all(str(i) in by_id for i in ids)):
        return M._plan(task, card, [by_id[str(i)] for i in ids])
    return M._plan(task, card, pick)  # unusable answer: Maya's pick goes in
