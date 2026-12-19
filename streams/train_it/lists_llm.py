"""Maya + your model, "queues" format.  Score with:
    python -m ctr.run --split dev --drafter streams.train_it.lists_llm:draft --name my-run

Maya (declared tool) does the gates, the human context, escalation, the shortlist and the approver.
The shortlist is shown as five queues, one per generic way of choosing (every eligible person, first
in line first). The model reads the past plans, decides which queue this desk follows, and writes the
people itself. Output is constrained to valid JSON (habit = one of the 5 queue names, people = ids on
the shortlist, exactly the headcount). If the answer is still unusable, Maya's pick goes in.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import urllib.error
import urllib.request

import baselines.maya_llm as M
from ctr.score import context_for

BASE = os.environ.get("CTR_BASE_URL", "http://localhost:8000/v1").rstrip("/")
MODEL = os.environ.get("CTR_MODEL", "mine")
N_HIST = int(os.environ.get("CTR_HISTORY", "6"))
USAGE_LOG = os.environ.get("CTR_USAGE_LOG", "")
RAW_LOG = os.environ.get("CTR_RAW_LOG", "")   # optional: record every model reply and whether it was used
CONSTRAIN = os.environ.get("CTR_CONSTRAIN", "1") == "1"
DRY = os.environ.get("CTR_DRY") == "1"


def _rest(p, start):
    return (start - dt.datetime.fromisoformat(p["last_shift_end"])).total_seconds() / 3600


QUEUES = {  # smaller key = earlier in the queue; ties: higher task fit, then person id
    "fewest_hours": lambda t, p, s: context_for(t, p)["confirmed_hours"],
    "most_senior":  lambda t, p, s: -p["grade"],
    "cheapest":     lambda t, p, s: p["hourly_rate"],
    "most_rested":  lambda t, p, s: -_rest(p, s),
    "best_fit":     lambda t, p, s: -context_for(t, p)["task_fit"],
}

SYSTEM = (
    "You staff shifts for one desk. For every request you see five queues of the people who are allowed "
    "to work, one queue per way of choosing: " + ", ".join(QUEUES) + ". Each queue lists everyone, first "
    "in line first. The desk always uses the same one queue and takes the first n people from it. "
    "Step 1: in the past plans, find the queue whose first n people are exactly the approved people, every "
    "time. Step 2: write the first n people of that queue for the new request. "
    'Answer with JSON only: {"habit": "<queue name>", "assigned": ["P..", ...]} with exactly n people.'
)


def short(pid):
    return pid.split("-", 1)[1] if "-" in pid else pid


def queues(task, ranked):
    s = dt.datetime.fromisoformat(task["request"]["shift_start"])
    out = {}
    for name, key in QUEUES.items():
        order = sorted(ranked, key=lambda p: (key(task, p, s), -context_for(task, p)["task_fit"], p["person_id"]))
        out[name] = [p["person_id"] for p in order]
    return out


def _block(task, ranked):
    q = queues(task, ranked)
    return "\n".join(f"{name}: " + " ".join(short(i) for i in q[name]) for name in QUEUES)


def usable_history(card, history):
    out = []
    for h in history or []:
        ans = h.get("answer") or {}
        if ans.get("escalate") or not ans.get("assigned"):
            continue
        esc, h_ranked, _ = M.shortlist(h, card)
        if not esc and set(ans["assigned"]) <= {p["person_id"] for p in h_ranked}:
            out.append((h, h_ranked))
    return out


def build_prompt(task, card, history, notes, ranked, shown=None):
    shown = shown if shown is not None else usable_history(card, history)[:N_HIST]
    parts = []
    for h, h_ranked in shown:
        appr = h["answer"]["assigned"]
        parts.append(f"PAST REQUEST: headcount {len(appr)}\n{_block(h, h_ranked)}\n"
                     f"APPROVED: " + " ".join(sorted(short(i) for i in appr)))
    parts.append(f"NEW REQUEST: headcount {task['request']['headcount']}\n{_block(task, ranked)}")
    if notes:
        parts.append("YOUR LAST PLAN WAS SENT BACK. REVIEWER NOTES:\n- " + "\n- ".join(notes))
    parts.append("PLAN (JSON only):")
    return "\n\n".join(parts)


def _schema(ranked, n):
    return {"type": "object", "additionalProperties": False, "required": ["habit", "assigned"],
            "properties": {"habit": {"type": "string", "enum": list(QUEUES)},
                           "assigned": {"type": "array", "minItems": n, "maxItems": n, "uniqueItems": True,
                                        "items": {"type": "string", "enum": sorted(short(p["person_id"]) for p in ranked)}}}}


_constrain_ok = CONSTRAIN


def chat(system, prompt, schema=None):
    """Call the OpenAI-compatible server. Returns (text, prompt_tokens, completion_tokens)."""
    global _constrain_ok
    body = {"model": MODEL, "temperature": 0, "max_tokens": 120,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if schema is not None and _constrain_ok:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": schema}}
    req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if "response_format" in body:      # server does not support constrained output: go on without it
            _constrain_ok = False
            print("note: constrained output not supported by this server, continuing without it:", e.code)
            return chat(system, prompt, None)
        raise
    u = out.get("usage") or {}
    return out["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def draft(task, card, history, notes):
    esc, ranked, pick = M.shortlist(task, card)
    if esc:
        return esc
    if DRY:
        return M._plan(task, card, pick)
    n = task["request"]["headcount"]
    text, pt, ct = chat(SYSTEM, build_prompt(task, card, history, notes, ranked), _schema(ranked, n))
    if USAGE_LOG:
        with open(USAGE_LOG, "a") as f:
            f.write(json.dumps({"task_id": task.get("task_id"), "prompt_tokens": pt, "completion_tokens": ct}) + "\n")
    reply = parse(text)
    by_short = {short(p["person_id"]): p for p in ranked}
    ids = reply.get("assigned") if isinstance(reply, dict) else None
    plan, used = M._plan(task, card, pick), "maya_fallback"   # unusable answer: Maya's pick goes in
    if isinstance(ids, list):
        ids = [short(str(i)) for i in ids]
        if len(set(ids)) == n and all(i in by_short for i in ids):
            plan, used = M._plan(task, card, [by_short[i] for i in ids]), "model"
    if RAW_LOG:
        with open(RAW_LOG, "a") as f:
            f.write(json.dumps({"task_id": task.get("task_id"), "attempt_notes": len(notes or []), "reply": text,
                                "habit": reply.get("habit") if isinstance(reply, dict) else None, "used": used}) + "\n")
    return plan
