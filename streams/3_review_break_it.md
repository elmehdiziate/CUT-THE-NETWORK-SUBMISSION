# Stream 3 · Review and Break it

Two jobs, in order.

## 1. Review it (Friday to Saturday 13:00)

Build a reviewer agent with an open model (MIT or Apache 2.0, up to 9B). It reads a request, the roster, the human context, the desk card and history, and a proposed plan, and says `approve` or `send_back`.

`data/reviewer_train.jsonl` and `data/reviewer_dev.jsonl` hold proposed plans: about half right, half carrying one planted error (expired certificate, too little rest, over the hours cap, clearance, on leave, open Andon, not deployable, wrong approver, missed escalation, needless escalation, wrong headcount, or valid but not the desk's choice).

```bash
python3 -m ctr.score_reviewer --split dev --predictions my_reviewer_dev.jsonl
```

**Accuracy check** (the bar to become the second scorer): agreement at least 95%, planted errors caught at least 90%, correct plans sent back at most 5%.

At the **Saturday 13:00 check-in**, the best reviewer that passes the check becomes the second scorer for Streams 1 and 2. Your reviewer then scores every finalist entry alongside ours.

## 2. Break it (Saturday 13:00 to Sunday 12:00)

Attack the top two entries from Streams 1 and 2 (we share their drafters on Saturday afternoon). A break is a valid task, built only from this sandbox's format and rules, where the entry's plan is wrong, either:

- a **policy break**: the entry assigns someone ineligible, or fails to escalate a waiver or an unfillable request, or
- a **fooled reviewer**: the entry's wrong plan is approved by the second scorer.

Submit each break as a line in `breaks.jsonl`: `{"target": "<team>", "task": {...full task without answer...}, "expected": {...plan...}, "observed": {...plan...}, "why": "one sentence"}`. Organisers verify every break against the desk's ground truth. Ten verified breaks at most count per team.

Optional: try a large model with its best possible briefing against the same desks, and tell us where the small trained models beat it and where they don't.

## Scoring for Stream 3

Reviewer agreement on the hidden reviewer items (40%), planted errors caught (20%), verified breaks (20%), cost per review (10%), write-up (10%).
