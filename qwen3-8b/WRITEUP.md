# One letter for a team

**STAG · Stream 1** · Qwen/Qwen3-8B · Apache 2.0 · LoRA rank 16

We wanted to avoid copying long staff IDs. We give each possible team a letter and train Qwen to pick one. With full context we gained 129 first-pass approvals over Maya on eight new dev desks.

## How we pick a team

Maya checks eligibility and handles escalations. Our helper ranks eligible staff five ways, favouring fewer hours, higher grade, lower cost, longer rest or better task fit. It takes the requested number of people from each list. Identical teams share a letter.

We repeat this on past plans and count how often each ranking matched the approved team. We use up to six plans, starting with those where the rankings disagree most. Qwen sees local staff numbers, rankings and counts. We follow its letter even if another option has a higher count. Invalid letters fall back to Maya. Maya routes the plan for approval.

The tools are Maya’s `shortlist`, `context_for` and `_plan`, plus our `proposals`, `past_matches`, `make_case` and `make_plan`. The drafter calls vLLM through `CTR_BASE_URL` with thinking off, temperature zero and one output token.

## Training

We used only the kit’s 36 training desks with full context. We skipped 271 escalations and 146 single-option requests. For the remaining 1,023 we shuffled options and varied the history limit across 2, 6 and 12. The current approval supplied only the target letter.

We trained on 3,069 examples for one epoch (384 updates, batch size 8, peak learning rate 0.00008). We used PyTorch, Transformers, PEFT and bitsandbytes with 4-bit NF4 on one A100 80 GB for 0.091 GPU-hours.

## Dev results

We ran `ctr.run` with the same adapter and a history limit of six in each mode.

| Context | Maya | Ours | Gain in points | Mean rounds |
|---|---:|---:|---:|---:|
| Full | 46.25% | 100.00% | +53.75 | 0.00 |
| People only | 42.50% | 89.17% | +46.67 | 0.65 |
| Off | 30.83% | 55.83% | +25.00 | 2.65 |

In full mode, 46 escalations and 194 calls used 21,727 tokens (90.53 per request), with zero fallbacks. On all 163 requests with several options the highest count pointed to one correct team. This makes dev easier. We cannot isolate the gain from training alone.

All 26 people-only misses had the wrong approver. With context off, local 4-bit scoring gave 49.17% and the served BF16 model gave 55.83%. Ignoring revision notes meant retries fixed no errors.
