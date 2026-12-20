"""SFT team selection. Only past plans contain approvals. Only the model picks a letter."""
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
