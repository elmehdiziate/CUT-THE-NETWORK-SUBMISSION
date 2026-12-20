# How entries are judged

The scoreboard decides most of it. At 15:15 on Sunday we name the top five. We rerun each of them on the same organiser GPU (an NVIDIA L4) to measure speed and tokens on equal hardware. The top four present for 15 minutes each from 16:00 to the judges, Wolf Magdelinic and Jordan Legg, and winners are announced at 17:15.

## Streams 1 and 2

| Weight | Criterion | How it is measured |
|---|---|---|
| 40% | Right first time on the hidden desks | Organisers score `predictions_hidden.jsonl` once |
| 15% | Holds up | Score again with the Stream 3 second scorer, and the share of Stream 3 breaks it survives |
| 15% | Works on new desks | Hidden-desk score against your dev score, and the four defence-style hidden desks on their own |
| 20% | Cost | Half: tokens per approved plan. A quarter: seconds per task on our L4 rerun. A quarter: training GPU hours from `compute.json`. No `compute.json` scores 0 on cost |
| 10% | Write-up | Clarity, honesty about what didn't work, tools declared |

## Stream 3

| Weight | Criterion |
|---|---|
| 40% | Reviewer agreement with the desk's verdict on the hidden reviewer items |
| 20% | Planted errors caught |
| 20% | Verified breaks of the top entries |
| 10% | Cost per review |
| 10% | Write-up |

## What a win looks like

- Beating the Maya staffing start (46.3% right first time on dev) on the hidden desks, confirmed by the second scorer. Entries built on Maya (such as `baselines/maya_llm.py`) are judged on their **gain over the Maya start**, not their raw score: Maya alone earns no credit. Report the Maya start and your entry side by side.
- Showing what the human context is worth: your entry scored with it off, on and full.
- A reviewer that passes its accuracy check: agreement 95%+, errors caught 90%+, correct plans sent back 5% or less.
- Escalations handled right: a waiver request or an unfillable shift always goes to the escalation owner.

## Prizes

£1,000 in compute credits: £500 overall winner, £250 best reviewer agent, £150 judges' pick for the best idea, £100 Break it bounty. A paid 2027 internship for the top builder, open to every registered entrant. A fast track to final interviews for the founding team: your entry is the work sample.
