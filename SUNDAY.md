# Submission guide (for the team)

Deadline: **Sunday 20 Dec, 15:00 UK**. Hidden inputs are posted in Discord at **12:00**. Aim to post the repo link by **14:00**.

You need: a Kaggle account with phone verification (for GPUs), git on a computer, and a GitHub account.

---

## A. Tonight (about 1 hour, most of it waiting)

### A1. Put the repo on GitHub
The trained model file `adapter/adapter_model.safetensors` is 74 MB. GitHub's website upload stops at 25 MB, so **use git from a terminal**. GitHub accepts files up to 100 MB this way, with a warning for files over 50 MB.

1. On github.com: **New repository** → name it (e.g. `cut-the-rework-stream1`) → **Public** → don't add a README or licence (we have both) → **Create**.
2. In a terminal, inside this folder:
   ```bash
   git init
   git add .
   git commit -m "Stream 1: queues + LoRA (Qwen2.5-1.5B)"
   git branch -M main
   git remote add origin https://github.com/<user>/<repo>.git
   git push -u origin main
   ```
3. On GitHub, check that `adapter/adapter_model.safetensors` (74 MB) and the `runs/` folder are there.
4. In `README.md` and `WRITEUP.md`, replace `TEAM_NAME` with your team name, then commit and push again.

### A2. Put the trained model on Kaggle (a private dataset)
1. kaggle.com → **Create → New Dataset**.
2. Upload the files from the repo's `adapter/` folder (at least `adapter_config.json` and `adapter_model.safetensors`, but all of them is fine).
3. Title: `ctr-adapter-qwen15b` → keep it **Private** → **Create**.
4. If another teammate will run Sunday's notebook: open the dataset → **Settings → Sharing** → add them.

### A3. Rehearsal run (do it tonight, so Sunday is short)
1. kaggle.com → **Create → New Notebook** → **File → Import Notebook** → choose `notebooks/02_submission.ipynb`.
2. Right panel: **Accelerator = GPU T4 x2**, **Internet = On**.
3. Right panel: **Add Input → Your Datasets → `ctr-adapter-qwen15b`**.
4. **Save Version → Save & Run All (Commit) → Save.** It takes about 40 minutes. You can close the browser.
5. Open the version → **Output** tab → download `submission_outputs.zip`.

**What a good rehearsal looks like** (in the version's log, or `runs/sub-dev-*/summary.json`):

| Line | Expected |
|---|---|
| `MODE =` | `vllm` (or `transformers` if vLLM didn't start, which is still fine) |
| `dev full: right first time` | about **99%** (overnight: 99.6%) |
| `dev on` | about **88–89%** |
| `dev off` | about **60–61%** |
| `rehearsal score (first pass)` | the same as dev full |

The organisers rerun the top entries and require them to land within 2 points of the submitted score, so a dev full result through vLLM close to 99.6% is exactly what we want to see.

6. From the zip, copy `submission/runs/sub-dev-full`, `sub-dev-on` and `sub-dev-off` into the repo's `runs/` folder, and `submission/compute.json` over the repo's `compute.json`. Commit and push.

**If the rehearsal is far off** (for example dev full below 95%), don't change anything yourself: send the `submission_outputs.zip` and the version log to whoever has the full context.

---

## B. Sunday (about 30 minutes of work)

1. **12:00:** download the four files from Discord: `tasks_hidden.jsonl`, `desks_hidden.jsonl`, `history_hidden.jsonl`, `reviewer_hidden.jsonl`.
2. kaggle.com → **Create → New Dataset** → upload the four files → title `ctr-hidden` → **Private** → **Create**.
3. Open last night's submission notebook (**Your Work → Code**) → **Edit**.
4. **Add Input → Your Datasets → `ctr-hidden`**. The adapter dataset should still be attached; check it is.
5. In the settings cell, set `RUN_DEV_REHEARSAL = False` (it ran last night). Keep `RUN_HIDDEN = True`.
6. **Save Version → Save & Run All (Commit) → Save.** About 15–25 minutes, mostly installing vLLM.
7. Open the version's log and check the line that starts with `predictions:`:
   - the number of predictions equals the number of hidden tasks (the notebook stops with an error if not)
   - `model answers used vs Maya fallback` is almost all `model`
8. **Output** tab → download `submission_outputs.zip`.
9. Copy `submission/predictions_hidden.jsonl` into the **repo root**, and `submission/compute.json` over the repo's `compute.json`. Commit and push:
   ```bash
   git add predictions_hidden.jsonl compute.json runs
   git commit -m "Hidden predictions"
   git push
   ```
10. Post the repo link in **#submissions** on Discord: team name + "Stream 1".

**Run the hidden inputs once.** We never see hidden scores, so nothing is tuned on them. If a run crashes before writing predictions, fix the cause and run again. Don't rerun just to get a different answer.

---

## C. If something goes wrong

| Problem | What to do |
|---|---|
| `Adapter not found` | The adapter dataset isn't attached: **Add Input → `ctr-adapter-qwen15b`** |
| `missing tasks_hidden.jsonl` | The hidden dataset isn't attached, or the files are inside a zip: upload the four `.jsonl` files themselves |
| `vLLM did not start` | Nothing to do: the notebook switches to `transformers` by itself and still writes predictions |
| No GPU / "waiting for accelerator" | Wait a few minutes and retry. Check the accelerator says **GPU T4 x2**, not TPU |
| Everything fails and it's after 14:15 | **Safety net:** Maya-only predictions run on any laptop in seconds. They score about Maya's level, but they're valid. From the repo root: `CTR_DRY=1 python streams/train_it/predict.py --data-dir <folder with the hidden files> --split hidden --out predictions_hidden.jsonl`, then commit, push and post. Say in Discord that the model run failed |

## D. Final checklist before posting

- [ ] Repo is **public** and opens in a private browser window
- [ ] `predictions_hidden.jsonl` in the repo root, one line per hidden task
- [ ] `run.json`, `compute.json`, `WRITEUP.md`, `README.md` in the repo root, with `TEAM_NAME` replaced
- [ ] `adapter/adapter_model.safetensors` present (74 MB)
- [ ] `runs/` has the dev summaries (full / on / off)
- [ ] `notebooks/02_submission.ipynb` and `streams/train_it/` present (the organisers rerun from these)
