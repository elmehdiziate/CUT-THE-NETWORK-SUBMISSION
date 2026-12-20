# Stream 1 · Train it

**Goal:** a fine-tuned open model whose **first** plan is approved on desks it has never seen. The defence-style desks in the hidden test count like any other.

## You start from Maya, not from zero

`baselines/maya_llm.py` is your starting point. Maya does the part that is already solved, as declared tools: it applies the desk's rules and the human context, escalates what must be escalated, builds a ranked shortlist of everyone eligible, and works out who signs. **Your model does the part that is not solved: choosing between eligible people the way this desk does.** That habit is only in the desk's past approved plans.

If your model's answer is unusable (bad JSON, wrong headcount, someone not on the shortlist), Maya's own pick goes in. So an untrained model starts at the Maya score, **46.3% right first time on dev**, and everything above that is what your model adds. You are judged on that gain.

## Start here

1. `python3 streams/train_it/make_sft.py` builds prompt and completion pairs from the 36 train desks: each prompt is Maya's shortlist plus 6 of the desk's past approved plans, each completion is who the desk approved.
2. Open `streams/train_it/train_it_colab.ipynb`: LoRA fine-tune of `Qwen/Qwen2.5-0.5B-Instruct` (Apache 2.0) on a free T4. The default run trains in about 10 minutes.
   - Before scoring, **restart the session** (Colab: Runtime > Restart session). Training keeps the GPU memory, and the model server needs it. Your adapter is saved, so nothing is lost; the notebook tells you where.
3. Serve your adapter behind an OpenAI-compatible endpoint and score dev with `baselines.maya_llm:draft`.
4. No GPU yet? `CTR_DRY=1 python3 -m ctr.run --split dev --drafter baselines.maya_llm:draft --name dry` runs the same pipeline with Maya's pick every time, so you can check your setup. It prints 46.3%.

## What moves the score

- The **unwritten habit** is the whole game. Each desk picks by one of a handful of habits (who has worked least, who is most senior, who costs least, who has rested longest, who fits best). The model has to work out which from the past plans in the prompt, on desks it never saw in training. Train for that skill, not for memorising desks.
- More past plans make the habit easier to see and the prompt longer. Show how your score changes with `--history` (and `CTR_HISTORY` when you score). Prompts are about 1,600 tokens at 6 past plans and up to 3,300 at 12.
- What you put on the shortlist matters. `maya_llm.py` shows confirmed hours, grade, hourly rate, rest hours and task fit. Change the columns, the order or the wording, as long as the model makes the choice.
- Score your model with `--maya off`, `on` and `full` (build the training data with the same `--maya` setting) and report all three.

## Harder route (optional)

`make_sft.py --route bare` with `baselines.llm_drafter:draft` asks the model to do everything itself: read the rules, the roster and the human context, pick the people and the approver. It starts near 0% right first time, its prompts are about 4,500 tokens and training is about four times slower. Take it only if that is the question you want to answer, and say so in your write-up.

## Floor and targets (dev)

| | Right first time |
|---|---|
| Rules-only floor, human context off | 30.8% |
| Maya start (`baselines/maya_staffing.py`, and `maya_llm.py` before training) | 46.3% |
| Stretch | 90%+ on the hidden desks with a model up to 9B |

## Report with your entry

Base model and licence, training data used, `--history`, steps or epochs, GPU type and hours, the Maya start and your dev score side by side, and one paragraph on what worked.
