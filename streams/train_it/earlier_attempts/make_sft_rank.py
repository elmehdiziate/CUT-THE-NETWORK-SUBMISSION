"""Training data for the rank-format drafter (streams/train_it/rank_llm.py). TRAIN split only.

    python streams/train_it/make_sft_rank.py --out sft_rank.jsonl --samples 2

--samples N : each task appears N times, each time with a different random set of past plans
              (Path 1: more varied examples, so the model must read the pattern, not memorise).
"""
from __future__ import annotations

import argparse, json, os, random, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctr.score import load_split, view  # noqa: E402
from make_sft_habit import desk_habit   # noqa: E402  (labels for TRAIN desks only)
import rank_llm as R                    # noqa: E402
import baselines.maya_llm as M          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", type=int, default=6)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--maya", default="full", choices=["off", "on", "full"])
    ap.add_argument("--out", default=str(ROOT / "sft_rank.jsonl"))
    a = ap.parse_args()
    rng = random.Random(0)

    tasks, cards, history = load_split(ROOT / "data", "train")
    by_desk = {}
    for t in tasks:
        by_desk.setdefault(t["desk_id"], []).append(t)
    habit_of = {d: desk_habit(cards[d], history[d] + by_desk.get(d, [])) for d in cards}
    print("habit per train desk:", dict(Counter(habit_of.values())))

    seen = {d: [view(h, a.maya, keep_answer=True) for h in hs] for d, hs in history.items()}
    pool = {d: R.usable_history(cards[d], seen[d]) for d in cards}
    rows = []; skipped = 0
    for t in tasks:
        card = cards[t["desk_id"]]
        v = view(t, a.maya)
        esc, ranked, pick = M.shortlist(v, card)
        if esc or t["answer"]["escalate"] or not set(t["answer"]["assigned"]) <= {p["person_id"] for p in ranked}:
            skipped += 1
            continue
        answer = json.dumps({"habit": habit_of[t["desk_id"]], "assigned": sorted(t["answer"]["assigned"])})
        for _ in range(a.samples):
            shown = rng.sample(pool[t["desk_id"]], min(a.history, len(pool[t["desk_id"]])))
            q = R.build_prompt(v, card, None, [], ranked, pick_hist=shown)
            rows.append({"prompt": [{"role": "system", "content": R.SYSTEM}, {"role": "user", "content": q}],
                         "completion": [{"role": "assistant", "content": answer}]})
    rng.shuffle(rows)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} examples to {a.out} ({skipped} tasks skipped: Maya escalates them)")


if __name__ == "__main__":
    main()
