"""Where does the model go wrong? Run from the kit folder with the vLLM server up:
    python streams/train_it/diagnose.py --limit 0        (0 = all dev tasks)

For each dev task the model is asked about, it records:
  - did the model give a usable answer?
  - did it name the desk's real habit?   (dev habits are worked out here ONLY to check, never to train)
  - were the people right?
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctr.score import load_split, view
import baselines.maya_llm as M
from baselines.llm_drafter import _chat_with, parse
from make_sft_habit import desk_habit

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--maya", default="full")
ap.add_argument("--format", default="rank", choices=["rank", "plain"])
a = ap.parse_args()
tasks, cards, history = load_split(ROOT / "data", "dev")
by_desk = {}
for t in tasks: by_desk.setdefault(t["desk_id"], []).append(t)
true_habit = {d: desk_habit(cards[d], history[d] + by_desk.get(d, [])) for d in cards}

stats = Counter(); per_desk = {}; examples = []
for t in tasks[: a.limit or None]:
    card = cards[t["desk_id"]]
    past = [view(h, a.maya, keep_answer=True) for h in history[t["desk_id"]]]
    v = view(t, a.maya)
    esc, ranked, pick = M.shortlist(v, card)
    if esc or t["answer"]["escalate"]:
        continue
    if a.format == "rank":
        import rank_llm as R
        reply_text = _chat_with(R.SYSTEM, R.build_prompt(v, card, past, [], ranked))
    else:
        reply_text = _chat_with(M.SYSTEM, M.build_prompt(v, card, past, [], ranked, pick))
    r = parse(reply_text) or {}
    ids = {p["person_id"] for p in ranked}
    got = r.get("assigned") if isinstance(r.get("assigned"), list) else None
    usable = got is not None and len(set(got)) == t["request"]["headcount"] and set(got) <= ids
    habit_ok = r.get("habit") == true_habit[t["desk_id"]]
    people_ok = usable and sorted(got) == sorted(t["answer"]["assigned"])
    maya_ok = sorted(p["person_id"] for p in pick) == sorted(t["answer"]["assigned"])
    d = per_desk.setdefault(t["desk_id"], Counter())
    for k, val in (("asked", 1), ("usable", usable), ("habit_right", habit_ok), ("people_right", people_ok),
                   ("habit_right_people_wrong", habit_ok and not people_ok), ("maya_would_be_right", maya_ok)):
        stats[k] += val; d[k] += val
    stats["said_" + str(r.get("habit"))] += 1
    if habit_ok and not people_ok and len(examples) < 3:
        examples.append((t["task_id"], r.get("assigned"), sorted(t["answer"]["assigned"])))

print("OVERALL (tasks where the model chooses):", dict(stats))
print("\nPER DESK  real habit  | asked usable habit_right people_right maya_right")
for dsk, c in sorted(per_desk.items()):
    print(f"{dsk} {true_habit[dsk]:13s} | {c['asked']:5d} {c['usable']:6d} {c['habit_right']:11d} {c['people_right']:12d} {c['maya_would_be_right']:10d}")
print("\nRight habit but wrong people (task, model, desk):")
for e in examples: print(" ", e)
