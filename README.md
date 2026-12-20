# Cut the Rework

**Team STAG · Stream 1 — Train it**

Maya can tell us who is allowed to work a shift. When several teams qualify, which one will the manager approve?

We give Qwen3-8B up to five teams and show it how well each selection method worked for that desk in the past. We fine-tuned it to pick one team by letter. With full context, the reviewer approved **240 of 240 dev plans on the first try**, up from 111 with Maya alone.

## How we choose a team

Take a training request from Marbury Ward (`D001-T013`). The ward needed two people. We tried five ways of ranking eligible staff and checked how often each one would have picked the exact team approved on six earlier shifts.

| Option | Who comes first | Past teams matched |
|:---:|---|---:|
| A | Fewest hours worked this week | 1/6 |
| B | Highest grade | 1/6 |
| **C** | **Lowest hourly rate** | **6/6** |
| D | Best fit for the task | 2/6 |
| E | Longest rest since the last shift | 1/6 |

Maya’s usual choice, the best fit for the task, matched two of the six approvals. Choosing by hourly rate matched all six. For this shift, that meant **team C**.

Two functions in [drafter.py](drafter.py) build this choice for every desk.

- `proposals` starts with Maya’s shortlist and takes the required number of people from each ranking. If two rankings produce the same team, they share a letter.
- `past_matches` repeats that process on earlier shifts. A ranking gets one point for each shift where it picked exactly the people the desk approved. We use up to six past plans at evaluation time, starting with the ones where the rankings produce the most distinct teams.

Qwen sees the options, match counts and a short number for each person. Its letter decides who works the shift. We map the letter back to staff IDs and ask Maya who can sign the plan. An invalid letter falls back to Maya’s pick. If a request needs a waiver or too few people qualify, Maya escalates it without calling Qwen.

## Training and augmentation

We started with 1,440 requests from 36 training desks. After removing 271 escalations and 146 requests where all five rankings picked the same team, we had **1,023 decisions** to learn from.

We made three versions of each decision, changing the order of the teams and showing up to 2, 6 or 12 past plans. The same Marbury pair became D, then C, then B. We wanted Qwen to follow the evidence even when the letters changed. The current approval supplied the training label and never appeared in the prompt.

We ran one epoch of supervised fine-tuning (SFT) on **3,069 examples** using QLoRA. We kept Qwen3-8B frozen in 4-bit precision and trained a rank-16 adapter to predict the correct letter. The 384 updates took about five and a half minutes on one A100 80 GB. The [training notebook](notebooks/Cut_the_Rework_Qwen3_8B_SFT.ipynb) shows how we built the examples and trained the adapter.

## Dev results

We ran the official `ctr.run` evaluator on 240 requests from eight desks held out of training. We used the same adapter in all three runs. A first-pass approval requires the right people, the right approver and the right decision about escalation.

| Information available | Maya alone | STAG | Gain in percentage points | Mean correction rounds |
|---|---:|---:|---:|---:|
| [Off](runs/qwen3-off/summary.json) · HR records only | 74/240 (30.83%) | 134/240 (55.83%) | +25.00 | 2.65 |
| [On](runs/qwen3-on/summary.json) · HR records and staff updates | 102/240 (42.50%) | 214/240 (89.17%) | +46.67 | 0.65 |
| [Full](runs/qwen3-full/summary.json) · Staff updates and signing limits | 111/240 (46.25%) | **240/240 (100%)** | **+53.75** | **0.00** |

Staff updates gave us **80 more approvals**. With HR records alone, a person can look available even if their confirmed hours would put them over the weekly limit. Maya can check those hours and any unresolved blockers in `on` mode.

All **26 remaining errors** came down to who could sign the plan. At Dunmore Depot (`D037-T013`), for example, the shift needed three people. The team lead could sign for at most two. With full context, Maya sent the same three names to the desk manager.

To understand the **240 first-pass approvals**, it helps to look at how many decisions Qwen actually faced. Maya handled 46 escalations and 31 shifts had only one candidate team. On each of the other 163 shifts, one option had more historical matches than any other. Qwen picked that option every time. The gain of 129 approvals over Maya measures the whole system. We still don’t know how Qwen would handle a tie.

We focused on the first draft. Our drafter ignores correction notes, so retries never fixed a missed plan. The evaluator counts each unresolved request as six rounds. That’s why the 26 misses in `on` mode average out to 0.65 rounds across 240 requests.

## Hidden submission

We generated [300 predictions](predictions_hidden.jsonl) in a single pass with full context on an NVIDIA L4. Maya handled 58 escalations and Qwen made 242 choices with no invalid letters. Generation took 24.2 seconds after server startup and averaged 89.81 tokens per request, including escalations. Only the organisers can score these predictions.

## Reproduce the dev results

With Git LFS and Python 3.10 or newer, run these commands from the repository root to check the adapter, saved scores and prediction file. No GPU is needed.

```bash
git lfs install --local
git lfs pull
python verify.py --final
```

For a fresh dev run, start the model server on a Linux GPU machine. We used vLLM 0.18.0 and Transformers 4.57.3.

```bash
vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --enable-lora --lora-modules mine=./adapter \
  --max-lora-rank 16 --dtype bfloat16 --max-model-len 2048 --generation-config vllm \
  --max-num-seqs 4 --gpu-memory-utilization 0.90 --enforce-eager
```

In a second Bash terminal, run all three modes. The new results go into separate folders under `runs/check-*`.

```bash
export CTR_BASE_URL=http://127.0.0.1:8000/v1 CTR_MODEL=mine CTR_HISTORY=6
GPU="$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)"
for arm in full on off; do
  python3 -m ctr.run --split dev --drafter drafter:draft --maya "$arm" --gpu "$GPU" --name "check-$arm"
done
```

For the organisers’ rerun, [run.json](run.json) points to `drafter:draft`. It takes the unlabelled request, desk card, approved history and an empty list of notes on the first pass. It calls the model through `CTR_BASE_URL` and never reads the saved predictions.

[Write-up](WRITEUP.md) · [Compute log](compute.json) · [Colab evaluation](Qwen3_8B_Submission.ipynb) · [Starter kit](KIT_README.md) · [Apache 2.0](LICENSE)
