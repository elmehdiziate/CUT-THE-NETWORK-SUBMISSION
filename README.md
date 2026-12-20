# STAG · A letter for each team

Stream 1 · Qwen/Qwen3-8B · LoRA rank 16

Maya checks eligibility. We compare five rankings with past approvals and give each possible team a letter. Qwen picks one letter. Maya routes the plan.

| Dev, first attempt | Maya | Our model |
|---|---:|---:|
| Full | 111/240 | [240/240](runs/qwen3-full/summary.json) |
| People only | 102/240 | [214/240](runs/qwen3-on/summary.json) |
| Off | 74/240 | [134/240](runs/qwen3-off/summary.json) |

[Method](WRITEUP.md) · [Run settings](run.json) · [Compute](compute.json) · [Kit](KIT_README.md)

## Running this entry

The [evaluation and submission notebook](Qwen3_8B_Submission.ipynb) uses this model and its saved adapter. The first two cells check the files and run dev. For a clone, run `git lfs pull` and zip the tracked files with the real weights at the root as `Qwen3_8B.zip`. A submitted archive will not start a second hidden pass.

Our [run settings](run.json) point to the drafter for the organisers. It reads only the request, the desk card and the supplied history. Set `CTR_BASE_URL` to the OpenAI-compatible endpoint and `CTR_MODEL` to the served LoRA alias. Call the drafter once per new request with full context and empty notes. It never reads saved predictions.

## Reproduce the dev run on a GPU

Use `python3 verify.py` for the saved scores or `python3 verify.py --final` to check a submitted archive. These checks use the CPU.

Start a GPU server from the same directory. The notebook uses vLLM 0.18.0 and Transformers 4.57.3.

```bash
vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --enable-lora --lora-modules mine=./adapter \
  --max-lora-rank 16 --dtype bfloat16 --max-model-len 2048 --generation-config vllm \
  --max-num-seqs 4 --gpu-memory-utilization 0.90 --enforce-eager
```

In a second terminal, point the client at the server. A judge can use their own endpoint and model alias.

```bash
export CTR_BASE_URL=http://127.0.0.1:8000/v1 CTR_MODEL=mine CTR_HISTORY=6
GPU="$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)"
for arm in full on off; do
  python3 -m ctr.run --split dev --drafter drafter:draft --maya "$arm" --gpu "$GPU" --name "check-$arm"
done
```

The single-pass script is `predict_hidden.py`. It calls the drafter once per request with full context. Only the organisers can score the hidden predictions.

[Original Colab run](notebooks/Cut_the_Rework_Qwen3_8B_SFT.ipynb). After retraining, the last two cells need the new results folder name and `qwen3_dev.py`.
