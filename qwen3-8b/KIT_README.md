# Cut the Rework · starter kit

**Fri 18 to Sun 20 Dec 2026 · online · hosted by WORK-SELF**

AI agents now draft real work. A person still checks it, sends it back and checks it again. Every correction round is time the agent was meant to save. This weekend you build the agent whose work is approved **first time**.

## The task

You staff shifts for fictional desks: hospital wards, depots, contact centres, and a set of plainly fictional defence-style units. Each task gives you:

- a **request**: the role, shift start, shift length, how many people, and sometimes a note
- the **roster**: who is on the desk, their grade, clearance, certificates and expiry dates, hours this week, when they last finished, hourly rate, and whether they are on leave (and, on defence-style desks, whether they are deployable)
- the **desk card**: the written rules (rest hours, weekly cap, certificates, clearance, sign-off ladder, escalation owner)
- the desk's **history**: 12 past requests with the plan the desk approved
- the **human context** (the `maya` block): what a staffing system of record does not hold. For each person: the hours they have confirmed (the HR record can be out of date), whether they have an open Andon (a blocker they raised that is not resolved), their fit to this kind of task, and whether they must be consulted first. For the desk: what the team lead is allowed to sign

You return a plan:

```json
{"assigned": ["D041-P03", "D041-P07"], "approver": "desk_manager", "escalate": false}
```

or, if the request asks to waive a rule or there are not enough eligible people:

```json
{"assigned": [], "approver": "staffing_committee", "escalate": true}
```

The reviewer approves a plan only if it matches what the desk approved. Otherwise it sends it back with notes, and you get up to five revisions. **Right first time** is the headline score; **mean correction rounds** is the second (0 if approved first time, 6 if never approved).

The catch: every desk has one way of choosing between eligible people that is **not written on its card**. You only see it in the desk's past approved plans.

## You start from Maya, not from zero

Staffing software already matches skills and availability. Plans still get sent back, for reasons the software cannot see: the HR record is out of date, someone has raised a blocker, the plan went to a person who cannot sign it. WORK-SELF's Maya staffing model holds that human context, and this kit gives it to you.

`baselines/maya_staffing.py` is your starting point. It gates first (a person who fails a gate is out, whatever their score), ranks the eligible by task fit, and routes the plan to the right approver. It does not know the desk's unwritten habit. Closing that gap is the challenge.

| On dev (240 tasks) | Human context | Right first time | Mean correction rounds |
|---|---|---|---|
| Rules-only floor | off | 30.8% | 4.15 |
| Maya staffing start | people | 42.5% | 3.45 |
| Maya staffing start | people and approver | 46.3% | 3.23 |
| Best possible if you learn every desk's habit | off | 60.8% | 2.35 |
| Best possible if you learn every desk's habit | people | 89.2% | 0.65 |
| Best possible if you learn every desk's habit | people and approver | 100% | 0 |

Run any drafter with `--maya off`, `--maya on` (people) or `--maya full` (people and approver, the default). The reviewer always judges against the full picture. Report all three in your write-up: how much of the human context your entry can use, and at what cost in tokens, is part of the result.

An honest note on what this proves. The desks' approved plans were generated to depend on the human context, so the gap between off and full is built in. What the weekend tests is whether a small open model can use that context and learn a desk's habit, first time, cheaply.

## The three streams

| Stream | You build | Gap it closes |
|---|---|---|
| **1 · Train it** | A fine-tuned open model whose first plan is approved on desks it has never seen | Staffing right first time on new desks, including defence-style ones |
| **2 · Scaffold it** | An agent around a fixed open model: rule checks, a desk card, retrieval of the right past plans, self-review | Stop out-of-policy requests reaching the wrong approver; find the fewest past plans a desk card needs |
| **3 · Review and Break it** | A reviewer agent that reaches the desk's verdict and catches planted errors, then attacks the top entries | A second scorer that passes its accuracy check; proof the best entries survive attack |

Guides: [`streams/1_train_it.md`](streams/1_train_it.md), [`streams/2_scaffold_it.md`](streams/2_scaffold_it.md), [`streams/3_review_break_it.md`](streams/3_review_break_it.md).

## Setup (5 minutes, no GPU needed)

```bash
git clone https://github.com/wolfmagdelinic-creator/cut-the-rework-kit.git
cd cut-the-rework-kit && unzip -oq kit.zip
python3 -m ctr.run --split dev --drafter baselines.policy_only:draft --name floor --maya off
python3 -m ctr.run --split dev --drafter baselines.maya_staffing:draft --name maya-start
```

On Windows, use `python` in place of `python3`, and unzip with `tar -xf kit.zip` (or right-click kit.zip, Extract All, into the same folder). No git? Use Code > Download ZIP on the GitHub page, unzip it, then unzip kit.zip inside it.

Python 3.10+ and the standard library only. You should see **30.8% right first time** for the floor (written rules on the HR record, human context off) and **46.3%** for the Maya staffing start.

### Free GPUs

You don't need to pay for compute. Prompts run to about 4,500 to 9,000 tokens, which is too slow on a laptop CPU, so use a free cloud GPU:

- **Kaggle Notebooks** (recommended): two T4 GPUs, about 30 GPU hours a week, free with a phone-verified account. Turn on "GPU T4 x2" and "Internet" in the notebook settings.
- **Google Colab free tier**: one T4 when available. Sessions can end early, so save your adapter to Google Drive.

Verify your Kaggle phone number before Friday: it can take a while. A laptop with a recent GPU (or an Apple M-series Mac with LM Studio) also works for small models.

To run your own model, serve it behind an OpenAI-compatible endpoint (vLLM on Kaggle or Colab is easiest: `vllm serve <model> --max-model-len 8192 --dtype half`; use 16384 if you show more than 3 past plans):

```bash
export CTR_BASE_URL=http://localhost:8000/v1 CTR_MODEL=<model> CTR_HISTORY=6
python3 -m ctr.run --split dev --drafter baselines.maya_llm:draft --name my-first-run --limit 40
```

`baselines/maya_llm.py` is Maya plus your model: Maya applies the rules and the human context and builds a ranked shortlist; your model picks from it the way the desk does, learning the habit from past plans. If the model's answer is unusable, Maya's pick goes in, so you start at 46.3%, not zero. `baselines/llm_drafter.py` is the harder route where the model does everything itself, rules included; it starts near 0%.

Your own drafter is any Python function `draft(task, desk_card, desk_history, notes) -> plan`.

## Data

| File | What | Train | Dev |
|---|---|---|---|
| `data/desks_*.jsonl` | Desk cards (written rules) | 36 desks (6 defence-style) | 8 desks (2 defence-style) |
| `data/history_*.jsonl` | 12 past approved plans per desk | 432 | 96 |
| `data/tasks_*.jsonl` | Requests with the roster, the `maya` human context and the approved plan in `answer` | 1,440 | 240 |
| `data/reviewer_*.jsonl` | Stream 3: proposed plans with verdicts and planted error types | 1,440 | 240 |

Train, dev and the hidden test use **different desks**. The hidden test (10 desks, 4 of them defence-style) is released as inputs only on **Sunday at 12:00 UK**, and is scored once by the organisers. Nobody sees its answers.

Everything is synthetic. Every desk, person, unit and rule is invented; the defence-style desks use no real units, ranks or rules. The human context values are synthetic seed values, not inferred from anyone.

## Rules

1. **The plan comes from an open model** under MIT or Apache 2.0, up to 9 billion parameters. Tools the model calls (an eligibility checker, date maths, retrieval) are allowed and must be declared. Maya's gates, shortlist and approver routing in `baselines/` count as declared tools. Hand-written code that hard-codes the desks' rules or preferences, without the model making the choice, is not an eligible entry: the model must choose the people.
2. Only this data set. Everything is built during the event.
3. Never train on dev or on the hidden inputs. Dev is for checking yourself.
4. Log your compute: GPU type and hours for every training and evaluation run (`compute.json`).
5. Submissions are released under Apache 2.0, so you keep the credit and everyone can learn from them. Winning methods are credited by name in the lab's technical paper.

## Weekend at a glance (UK time)

| When | What |
|---|---|
| Fri 18 Dec, 09:30 | Kickoff: the challenge, the rules, teams |
| Fri 18 Dec, 13:30 | Midday check-in: setup help, team matching |
| Sat 19 Dec, 13:00 | Midpoint check-in: first scoreboard read-out; best Stream 3 reviewer becomes the second scorer |
| Sun 20 Dec, 11:00 to 12:00 and 13:00 to 14:00 | Optional office hours, booked individually |
| Sun 20 Dec, 12:00 | Hidden test inputs released |
| Sun 20 Dec, 15:00 | **Submissions close** |
| Sun 20 Dec, 15:15 | Top five named; organisers rerun them on an L4 |
| Sun 20 Dec, 16:00 to 17:30 | Top four present (15 minutes each), judges confer, winners at 17:15 |

How to submit: [`SUBMISSION.md`](SUBMISSION.md). How you're judged: [`JUDGING.md`](JUDGING.md).
