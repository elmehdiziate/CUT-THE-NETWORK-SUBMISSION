"""Stream 1 helper: turn the train split into supervised fine-tuning pairs.

    python streams/train_it/make_sft.py                      # Maya plus your model (default)
    python streams/train_it/make_sft.py --route bare         # harder route: the model does everything

Each line is {"prompt": ..., "completion": ...} using the same prompt the drafter sends,
so a model trained here can be evaluated straight away with ctr.run:
  --route maya  -> baselines.maya_llm:draft   (starts at the Maya score; the model learns the desk's habit)
  --route bare  -> baselines.llm_drafter:draft (starts near 0%; the model must learn the rules too)
With --route maya, tasks Maya escalates are skipped: the model is never asked about them. Desks in train never appear in dev or in
the hidden test, so dev scores show how well you generalise to new desks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ctr.score import load_split, view  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="maya", choices=["maya", "bare"])
    ap.add_argument("--history", type=int, default=None, help="past approved plans in each prompt (maya 6, bare 3)")
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--out", default=str(ROOT / "streams/train_it/sft_train.jsonl"))
    ap.add_argument("--maya", default="full", choices=["off", "on", "full"],
                    help="human context in the prompt; use the same arm when you evaluate")
    a = ap.parse_args()
    if a.history is None:
        a.history = 6 if a.route == "maya" else 3
    os.environ["CTR_HISTORY"] = str(a.history)
    import baselines.llm_drafter as L  # reads CTR_HISTORY at import
    import baselines.maya_llm as M
    L.N_HIST = M.N_HIST = a.history
    tasks, cards, history = load_split(ROOT / "data", a.split)
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        seen = {d: [view(h, a.maya, keep_answer=True) for h in hs] for d, hs in history.items()}
        skipped = 0
        for t in tasks:
            card, past = cards[t["desk_id"]], seen[t["desk_id"]]
            if a.route == "bare":
                prompt = L.SYSTEM + "\n\n" + L.build_prompt(view(t, a.maya), card, past, [])
                completion = json.dumps(t["answer"])
            else:
                esc, ranked, pick = M.shortlist(view(t, a.maya), card)
                ids = {p["person_id"] for p in ranked}
                if esc or t["answer"]["escalate"] or not set(t["answer"]["assigned"]) <= ids:
                    skipped += 1  # Maya handles these, or the answer needs context this arm hides
                    continue
                prompt = M.SYSTEM + "\n\n" + M.build_prompt(view(t, a.maya), card, past, [], ranked, pick)
                completion = json.dumps({"assigned": sorted(t["answer"]["assigned"])})
            f.write(json.dumps({"prompt": prompt, "completion": " " + completion}) + "\n")
            n += 1
    print(f"wrote {n} pairs to {a.out}" + (f" ({skipped} tasks skipped: Maya escalates them or this arm hides what they need)" if a.route == "maya" else ""))


if __name__ == "__main__":
    main()
