# WRITEUP · `STAG` · Stream 1 (Train it)

## What we built
Qwen2.5-1.5B-Instruct (Apache 2.0) with a LoRA adapter, on top of Maya. Maya applies the written rules and the human context, handles escalation and routes the approver. **The model chooses the people.** It reads the desk's past approved plans, works out the desk's unwritten habit, and writes the person IDs for the new request.

The key design choice is the **queues view**: we show the eligible people in five generic orders (fewest hours, most senior, cheapest, most rested, best fit), for each of 6 past plans (with who was approved) and for the new request. The model answers `{"habit": ..., "assigned": [...]}`. That turns a numeric comparison across tables, which small models are bad at, into pattern matching, which they're good at.

## Results (dev, 240 tasks, right first time)

| Human context | Maya start | Ours | Best possible |
|---|---|---|---|
| full | 46.2% | **99.6%** | 100% |
| on | 42.5% | **88.8%** | 89.2% |
| off | 30.8% | **60.8%** | 60.8% |

**Gain over the Maya start: +53.4 points at full** (+46.3 on, +30.0 off). Mean correction rounds at full: 3.23 → 0.03. `--history 6`. Untrained same model: 58.3%. Validation (6 held-out train desks): 99.6%. Defence-style desks: 30/30, 29/30, and 40/40 on validation. The human context is worth 38.8 points to us (off → full), and the approver context alone 10.8 (on → full).

## What worked
Three things made the difference. First, **checking the prompt before training**: a perfect reader of the queues view scores 100 / 89.2 / 60.8%, the organisers' best possible, so all the information a model needs is there. Second, **turning the choice into pattern matching**: the queues view plus a short answer that names the habit before the people. Third, **training for a skill rather than for desks**: balanced habits, random past plans per example, no desk names, and 6 desks held out to prove it generalises.

## Why the number holds up
We held back 6 train desks as validation, and the score there matches dev, so nothing was memorised. A perfect reader of our prompt reaches exactly the organisers' best possible at every setting, and our misses at *on* and *off* are the same tasks it misses: at those settings the information is absent. Across all of dev the model made **one** genuine slip. Served through vLLM via `CTR_BASE_URL`, as the organisers rerun entries, it gave the same outcome on all 240 dev tasks at each setting. 128 dev tasks are right only because the model's choice differed from Maya's wrong pick, which proves the model is doing the choosing.

## Training and cost
LoRA r16 on all linear layers, loss on the answer only, 2,248 examples (281 steps), 3.0 GPU h on one T4. Data from the **train split only**: habits balanced (about 600 examples each), random 6-of-12 past plans per example. **One model for all three settings:** instead of a separate training set per `--maya` setting, each example is built under a random setting (full 50%, on 25%, off 25%), and the same adapter is scored at each. **849 tokens per approved plan**, about 1 s per task on a T4. A 0.5B variant scored 85.0% and cost *more* per approved plan (1,744 tokens), because it needed more retries.

## What didn't work
Attempt 1 (0.5B, raw-number shortlist) scored *below* Maya: it named the right habit at chance level and leaned on shortcuts (the desk name, Maya's suggestion). We'd wrongly assumed the fallback kept us above Maya. It only catches broken answers. Attempt 2 (rank columns, 60 steps) collapsed onto the most common habit. The fixes:
- check that the prompt contains the answer before training (perfect-reader test)
- remove the shortcuts
- balance the habits
- keep a validation split
- use a slightly bigger model

## Every tool the model's entry uses (declared)
1. **Maya:** gates on the rules and human context, escalation, shortlist, approver routing (`baselines/maya_llm.py`).
2. **Queues view of the shortlist** (`streams/train_it/lists_llm.py`): five generic orderings, no desk-specific logic.
3. **Answer check:** right headcount and on the shortlist, otherwise Maya's pick.
4. A request for **JSON-schema constrained output**. vLLM 0.35 declined it (HTTP 400) and the drafter carried on without it, so every reported score is without it.

**Declared openly:** training answers carry a habit label computed by a script from each *training* desk's own approved plans. The script never runs at scoring time and has never seen dev or hidden data.

## Risks
A desk with too few usable past plans can't be read by any model. A habit outside the five, or a different tie-break, would not be learned. None of our 44 desks shows either.