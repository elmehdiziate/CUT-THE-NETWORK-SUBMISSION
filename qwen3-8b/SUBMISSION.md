# How to submit

**Deadline: Sunday 20 Dec, 15:00 UK.** Late entries are not scored.

At **Sunday 12:00 UK** we post the hidden test inputs in Discord: `tasks_hidden.jsonl`, `desks_hidden.jsonl`, `history_hidden.jsonl` and `reviewer_hidden.jsonl`. Ten new desks, four of them defence-style. The hidden tasks carry the full human context. Run your entry on them **once**, first pass only, and submit.

One submission per team, as a link to a public repo (Apache 2.0) containing:

| File | Streams | What |
|---|---|---|
| `predictions_hidden.jsonl` | 1, 2 | One line per hidden task: `{"task_id": "...", "assigned": [...], "approver": "...", "escalate": true/false}` |
| `reviewer_hidden.jsonl` | 3 | One line per hidden reviewer item: `{"item_id": "...", "verdict": "approve" or "send_back"}` |
| `breaks.jsonl` | 3 | Your verified-break claims (see the Stream 3 guide) |
| `runs/<name>/summary.json` | all | Your best dev run from `ctr.run`, plus the same entry run with `--maya off` and `--maya on` (or `ctr.score_reviewer` output for Stream 3) |
| `compute.json` | all | `{"model": "...", "licence": "...", "params_b": 1.5, "gpu": "T4", "train_gpu_hours": 0.0, "eval_gpu_hours": 0.0, "tokens_per_plan": 0}` |
| `WRITEUP.md` | all | One page: what you built, what worked, what didn't, every tool your model calls |
| `drafter.py` or notebook | all | Code we can rerun to reproduce your hidden predictions |
| `run.json` | 1, 2 | How we rerun you on our L4: `{"base_model": "Qwen/Qwen2.5-0.5B-Instruct", "adapter": "adapter/" or null, "drafter": "module:function", "history": 6, "maya": "full"}`. Your drafter must reach the model through `CTR_BASE_URL` so we can count its tokens |

Post the repo link in `#submissions` on Discord with your team name and stream.

**Reproducibility and speed:** for the top five we rerun your code on the hidden inputs on our L4, timing every task and counting every token. If we can't get within two points of your submitted score, the entry drops out of the top five.
