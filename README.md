# Cut the Rework · Stream 1 (Train it) · queues + LoRA

**Team:** `STAG` · **Stream:** 1, Train it · **Model:** Qwen2.5-1.5B-Instruct (Apache 2.0) + LoRA adapter (`adapter/`)

A fine-tuned 1.5B model that reads a desk's past approved plans, works out the desk's unwritten habit for choosing between eligible people, and chooses the people for a new request itself. Maya (the kit's baseline tools) still handles the written rules, the human context, escalation and the approver.

The short version for judges is [`WRITEUP.md`](WRITEUP.md). This README is the full account: what we found, what we built, why, what failed along the way, and how to reproduce every number.

---

## 1. Results at a glance

Dev split, 240 tasks, 8 desks never seen in training. "Best possible" is the organisers' figure for a perfect habit-learner, which matches our own perfect-reader check (section 6).

| Human context | Maya start | **Ours** | Best possible | Mean correction rounds (Maya → ours) |
|---|---|---|---|---|
| **full** | 46.2% | **99.6%** | 100% | 3.23 → **0.03** |
| **on** | 42.5% | **88.8%** | 89.2% | 3.45 → 0.68 |
| **off** | 30.8% | **60.8%** | 60.8% | 4.15 → 2.35 |

- **Gain over Maya at full: +53.4 points.** The hidden test is scored at full.
- **6 training desks held back as validation** (never trained on): **99.6%** (Maya 55.0%).
- **Same model untrained (zero-shot): 58.3%**, so training adds 41 points.
- **Cost:** 849 tokens per approved plan, about 1 s per task on a T4. Training: 3.0 GPU hours on one T4.

Full table: [`results/results.md`](results/results.md) · desk by desk: [`results/per_desk.md`](results/per_desk.md) · every GPU run of the weekend: [`results/compute_log.json`](results/compute_log.json).

---

## 2. The task in one paragraph

Each task is a staffing request (role, shift, headcount) for a fictional desk, with the roster, the desk's written rules and the "human context" (confirmed hours, open blockers, task fit, approver limits). The answer is a plan: who is assigned, who signs it, and whether to escalate. A reviewer approves a plan only if it matches what the desk really approved. Maya already applies the written rules and the human context and routes the approver, so the open problem is **which of the eligible people the desk picks**. Every desk has one habit for that, it isn't written on the desk card, and it only shows in the desk's 12 past approved plans.

## 3. What we found in the data (before building anything)

We measured these on the train split, then confirmed them on dev:

1. **Every desk follows exactly one of five habits, with no exceptions.** Fewest confirmed hours, most senior, cheapest, longest rested, best task fit. On all 36 train desks and all 8 dev desks, one habit reproduces 100% of the approved plans.
2. **Ties are always broken by higher task fit.** This affects 10–13% of tasks, so a model has to get it right.
3. **6 past plans are enough** to pin the habit down on 35 of 36 train desks and on all 8 dev desks. 12 plans add no information, only tokens. (The one exception, D032, has only 3 usable past plans, and all five habits fit them equally.)
4. **The training desks are unbalanced:** 12 fewest-hours desks against 5 best-fit and 5 most-rested.
5. **Dev has no best-fit desk.** Our validation set does (D010), which is one reason we built one.

Finding 1 is why such a high score is possible: once a model reads the habit correctly, there's almost nothing left to get wrong. It's also why we could test our prompt for completeness (section 6).

## 4. How it works

```
request + roster + desk card + past plans
        │
        ▼
 MAYA (declared tools): gates on the rules + human context, escalation check, shortlist of everyone eligible
        │
        ▼
 QUEUES VIEW of the shortlist: five orderings of the same eligible people (one per generic habit),
 for each of the 6 past plans (with who the desk approved) and for the new request
        │
        ▼
 MODEL (Qwen2.5-1.5B + LoRA): {"habit": "<queue>", "assigned": ["P..", ...]}
        │      (asks the server for JSON-schema constrained output; vLLM 0.35 declined it, so our results are without it)
        ▼
 ANSWER CHECK: right headcount, everyone on the shortlist? If not, Maya's pick goes in
        │
        ▼
 MAYA: approver from the cost ladder + approver context  →  plan
```

**The prompt** (about 850–1,000 tokens), for each past plan and then the new request:

```
PAST REQUEST: headcount 2
fewest_hours: P08 P03 P10 P06
most_senior: P08 P03 P06 P10
cheapest: P10 P08 P03 P06
most_rested: P06 P03 P08 P10
best_fit: P08 P03 P06 P10
APPROVED: P08 P10
...
NEW REQUEST: headcount 2
<five queues>
PLAN (JSON only):
```

The model has to find the queue whose first *n* people match the approved people in the past plans, then take the first *n* of that queue for the new request. Desk names and Maya's own suggestion are left out on purpose, so the model can't learn shortcuts such as "this desk name means cheapest" or "copy Maya".

**Code:** `streams/train_it/lists_llm.py` (the drafter, reaches the model through `CTR_BASE_URL`) · `streams/train_it/hf_llm.py` (the same drafter with the model in-process, used for our own scoring) · `streams/train_it/predict.py` (hidden predictions).

## 5. Training

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct`, Apache 2.0, 1.5B parameters |
| Method | LoRA r=16, alpha=32, dropout 0.05, all linear layers; supervised fine-tuning, loss on the answer only; chat format, so training and serving see the same template |
| Data | `make_sft_lists.py`, **train split only**; 30 desks (6 held back for validation); 3,114 examples |
| Labels | Each training desk's habit is computed from its own approved plans and written into the training answer. Used only to build training data, never at run time |
| Balancing | Rarer habits get more samples: about 600 examples per habit |
| Augmentation | Each task appears several times, with a different random 6 of the desk's past plans each time, and under a random human-context setting (full 50%, on 25%, off 25%), so one model serves all three settings |
| Schedule | lr 2e-4, cosine, 10 warmup steps, batch 1 × 8 accumulation, max length 2,048 |
| Run | 281 steps (2,248 examples) in 3.0 h on one Kaggle T4 (3-hour time limit); loss 0.14 → 0.026 |

A Qwen2.5-0.5B model was trained alongside, on the second T4, as a cheaper comparison: 400 steps, 1.3 h, 85.0% on dev at full.

## 6. Why we trust the number (overfitting and validity checks)

| Check | Result |
|---|---|
| **Held-out validation desks** (6 train desks, one per habit plus a defence desk, never trained on) | 99.6%, the same as dev, so no sign of memorisation |
| **Dev desks** (never trained on, never used to tune anything) | 99.6% |
| **Defence-style desks** | D043 30/30, D044 29/30, D031 40/40 |
| **Is the model really choosing?** | 128 dev tasks are right *only* because the model's answer differed from Maya's pick, which was wrong |
| **Is the prompt complete?** A perfect reader that reads only our prompt text | 100 / 89.2 / 60.8%, exactly the organisers' best possible at full / on / off |
| **Are our misses model mistakes?** | At *on* and *off*, our misses are the same tasks the perfect reader misses (the information is hidden at those settings). The model made **one** genuine slip on dev and one on validation, both 3-person requests |
| **Leakage** | No validation-desk past plan appears in the training data (two identical one-person shortlists match by chance, as expected). Dev and train share no desks. The code that ran on Kaggle is byte-identical to the tested code |
| **Untrained baseline** | The same model without training: 58.3%, so the gain comes from training |
| **Served the way the organisers rerun it** (vLLM, OpenAI-compatible, `CTR_BASE_URL`) | Identical outcome on all 240 dev tasks at each of full / on / off (99.6 / 88.8 / 60.8), and the same through `predict.py`; 0 Maya fallbacks. See `runs/sub-dev-*` |

## 7. Rules and what we declare

| Rule | How we meet it |
|---|---|
| Open model, MIT or Apache 2.0, ≤ 9B | Qwen2.5-1.5B-Instruct, Apache 2.0 |
| The model must choose the people | The model writes the person IDs itself. Maya's pick is used only if the answer is unusable |
| Tools declared | Maya's gates, shortlist, escalation and approver routing (`baselines/maya_llm.py`); the queues view of the shortlist (`lists_llm.py`); the answer check with fallback to Maya's pick |
| Only this dataset; never train on dev | Training data comes from the train split only. Dev was used only to score |
| Compute logged | `compute.json` (submitted model); `results/compute_log.json` (every run, including failed attempts) |

**Declared openly:**
- **The queues view is a strong presentation of the shortlist.** It lists the eligible people in five generic orders. The Train guide allows changing "the columns, the order or the wording, as long as the model makes the choice". The model decides which order the desk follows and writes the people. No desk-specific rule or preference is coded anywhere.
- **Training labels come from a script.** It finds the habit of each training desk from that desk's approved plans, to write the training answers. It never runs when the entry is scored and knows nothing about dev or hidden desks.

## 8. What didn't work (and what we learned)

1. **Attempt 1: plain shortlist, Qwen2.5-0.5B, model writes the habit then the people (150 steps, 0.9 GPU h).** 35% on 40 dev tasks against Maya's 45% on the same tasks, so **worse than Maya**. Diagnosis: it named the right habit only 19% of the time (chance level) and never said "cheapest". It had to compare raw numbers across six tables, and it could shortcut through the desk name and Maya's suggestion. We'd wrongly assumed the fallback kept us at or above Maya. It only catches *broken* answers, not wrong ones.
2. **Attempt 2: rank-column format, Qwen2.5-0.5B, 60 steps.** 44.2% on dev. It answered "fewest_hours" 171 times out of 194: it had collapsed onto the most common habit in an unbalanced training set. It was also badly under-trained (480 examples).
3. **What changed for the run that worked:**
   - **Proved the prompt complete before training**, with a perfect-reader test.
   - **Made the job pattern-matching instead of arithmetic**, with the queues view.
   - **Balanced the habits** and **augmented** with random past-plan subsets and mixed context settings.
   - **Added a validation set** of held-out train desks, which we should have had from the start.
   - **Used a 1.5B model.**
   - **Replaced the vLLM server in our own evaluation** with in-process inference, after the server hung twice on Kaggle.

Lessons: test that the information is in the prompt before blaming the model; always keep a validation split from the training data; check class balance before training, not after the model collapses.

## 9. Limitations and risks on the hidden desks

- A desk with very few usable past plans can be impossible to read (like train desk D032). Errors there are unavoidable for any model.
- A habit outside the five, or a different tie-break, would not be learned. None of the 44 desks we have shows either.
- Our overnight scoring ran the model in-process (transformers). The organisers' rerun serves it through `CTR_BASE_URL`. We rehearsed that exact path with vLLM (`notebooks/02_submission.ipynb`) and got the same outcome on every dev task.

## 10. Reproduce

Everything runs from the repo root, which is the organisers' kit plus our files. Python 3.10+.

```bash
# CPU: baselines and the perfect-reader check of the prompt
python -m ctr.run --split dev --drafter baselines.maya_staffing:draft --name maya-full --maya full
python streams/train_it/oracle.py --split dev --maya full --name ceiling-full

# Build the training data (train split only; writes holdout.txt with the 6 validation desks)
python streams/train_it/make_sft_lists.py --out sft_lists.jsonl --holdout-out holdout.txt --samples 2

# Train (GPU): data, base model, max steps, time limit in hours, output folder
python train.py sft_lists.jsonl Qwen/Qwen2.5-1.5B-Instruct 400 3.0 adapter_new

# Score through an OpenAI-compatible server (as the organisers do)
vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-lora --lora-modules mine=./adapter --max-lora-rank 16 --max-model-len 4096 --dtype half
CTR_BASE_URL=http://localhost:8000/v1 CTR_MODEL=mine CTR_HISTORY=6 \
  python -m ctr.run --split dev --drafter streams.train_it.lists_llm:draft --name ours-dev-full --maya full

# Hidden predictions (first pass only, full context)
CTR_BASE_URL=http://localhost:8000/v1 CTR_MODEL=mine CTR_HISTORY=6 \
  python streams/train_it/predict.py --data-dir <folder with *_hidden.jsonl> --split hidden --out predictions_hidden.jsonl
```

On Kaggle (2 × T4), `notebooks/01_train_and_evaluate.ipynb` reproduces the whole overnight run (training both models in parallel and scoring everything, about 4 h). `notebooks/02_submission.ipynb` does the rehearsal and the hidden predictions (about 30–45 min).

## 11. Repo map

| Path | What |
|---|---|
| `README.md` · `WRITEUP.md` · `SUNDAY.md` | This document · one-page write-up · step-by-step guide for submission day |
| `predictions_hidden.jsonl` | Hidden-test predictions (added on Sunday) |
| `run.json` · `compute.json` | How to rerun us · compute for the submitted model |
| `adapter/` | The trained LoRA adapter, with `train_info.json` and `log_history.json` |
| `streams/train_it/lists_llm.py` | **The drafter** (queues view, model through `CTR_BASE_URL`, answer check, Maya fallback) |
| `streams/train_it/hf_llm.py` | The same drafter with the model in-process (transformers) |
| `streams/train_it/predict.py` | Hidden predictions; `--score` for a rehearsal on dev |
| `streams/train_it/make_sft_lists.py` | Training data: labels, validation hold-out, balancing, augmentation |
| `streams/train_it/oracle.py` | Perfect-reader check of the prompt (a test, not an entry) |
| `streams/train_it/report.py` | Builds the results table |
| `streams/train_it/earlier_attempts/` | The code of attempts 1 and 2, kept for the record |
| `train.py` · `pipeline.py` | LoRA training with a time limit · train-then-score pipeline for one GPU |
| `notebooks/` | `01_train_and_evaluate.ipynb` (overnight run) · `02_submission.ipynb` (rehearsal + hidden) |
| `results/` | Results table, desk-by-desk table, every overnight run (`rows.jsonl`, `summary.json`, token use), training and pipeline logs, validation desk list, compute log |
| `runs/` | `summary.json` of the submitted entry on dev at full / on / off |
| `ctr/`, `baselines/`, `data.tgz`, `streams/*.md`, `KIT_README.md`, `JUDGING.md`, `SUBMISSION.md` | The organisers' kit, unchanged (`KIT_README.md` is the kit's original README) |

Licence: Apache 2.0 (see `LICENSE`). Built during the Cut the Rework weekend, 18–20 Dec 2026, on the organisers' data only.