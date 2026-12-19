"""Training data for lists_llm.py. TRAIN split only, never dev.

    python streams/train_it/make_sft_lists.py --out sft_lists.jsonl --holdout-out holdout.txt

What it does
  * Labels each TRAIN desk with its habit (the queue that reproduces its approved plans). Labels are used
    only to write training answers; nothing here runs when the entry is scored.
  * Holds back 6 TRAIN desks (one per habit + one defence-style) as a validation set: never trained on.
  * Augmentation: every task is shown several times, each with a different random set of 6 past plans,
    and under a random human-context setting (full / on / off), so one model serves all three settings.
  * Balancing: rarer habits get more samples, so every habit is equally common in training.
"""
from __future__ import annotations

import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctr.score import load_split, view  # noqa: E402
import baselines.maya_llm as M          # noqa: E402
import lists_llm as L                   # noqa: E402


def desk_habit(card, plans):
    score = Counter()
    for x in plans:
        if x["answer"]["escalate"]:
            continue
        esc, ranked, _ = M.shortlist(x, card)
        if esc:
            continue
        q = L.queues(x, ranked); n = len(x["answer"]["assigned"])
        for name in L.QUEUES:
            if sorted(q[name][:n]) == sorted(x["answer"]["assigned"]):
                score[name] += 1
    return score.most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "sft_lists.jsonl"))
    ap.add_argument("--holdout-out", default=str(ROOT / "holdout.txt"))
    ap.add_argument("--holdout", type=int, default=1, help="1 = hold back 6 train desks for validation")
    ap.add_argument("--samples", type=int, default=2, help="base samples per task (rarer habits get more)")
    ap.add_argument("--arms", default="full:0.5,on:0.25,off:0.25")
    a = ap.parse_args()
    rng = random.Random(0)
    arms = [(k, float(v)) for k, v in (x.split(":") for x in a.arms.split(","))]

    tasks, cards, history = load_split(ROOT / "data", "train")
    by_desk = defaultdict(list)
    for t in tasks:
        by_desk[t["desk_id"]].append(t)
    habit_of = {d: desk_habit(cards[d], history[d] + by_desk[d]) for d in cards}
    print("habit per train desk:", dict(Counter(habit_of.values())))

    hold = []
    if a.holdout:
        for h in L.QUEUES:
            hold.append(sorted(d for d in cards if habit_of[d] == h)[0])
        hold.append(next(d for d in sorted(cards) if cards[d]["family"] == "defence" and d not in hold))
    Path(a.holdout_out).write_text(",".join(hold))
    print("validation desks (never trained on):", hold, [habit_of[d] for d in hold])

    train_desks = [d for d in cards if d not in hold]
    per_habit = Counter(habit_of[d] for d in train_desks)
    top = max(per_habit.values())
    rows = []
    for d in train_desks:
        k = max(1, round(a.samples * top / per_habit[habit_of[d]]))   # balancing
        pools = {arm: L.usable_history(cards[d], [view(h, arm, keep_answer=True) for h in history[d]]) for arm, _ in arms}
        for t in by_desk[d]:
            if t["answer"]["escalate"]:
                continue
            for _ in range(k):
                arm = rng.choices([x for x, _ in arms], [w for _, w in arms])[0]
                v = view(t, arm)
                esc, ranked, _ = M.shortlist(v, cards[d])
                if esc or not set(t["answer"]["assigned"]) <= {p["person_id"] for p in ranked} or not pools[arm]:
                    continue
                shown = rng.sample(pools[arm], min(L.N_HIST, len(pools[arm])))
                q = L.build_prompt(v, cards[d], None, [], ranked, shown=shown)
                appr = set(t["answer"]["assigned"])
                order = [L.short(i) for i in L.queues(v, ranked)[habit_of[d]] if i in appr]
                order += sorted(L.short(i) for i in appr if L.short(i) not in order)
                ans = json.dumps({"habit": habit_of[d], "assigned": order})
                rows.append({"prompt": [{"role": "system", "content": L.SYSTEM}, {"role": "user", "content": q}],
                             "completion": [{"role": "assistant", "content": ans}], "habit": habit_of[d], "arm": arm})
    rng.shuffle(rows)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} examples to {a.out}")
    print("habit balance:", dict(Counter(r["habit"] for r in rows)), "| arms:", dict(Counter(r["arm"] for r in rows)))


if __name__ == "__main__":
    main()
