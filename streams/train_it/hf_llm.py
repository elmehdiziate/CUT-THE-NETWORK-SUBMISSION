"""Same method as lists_llm.py (Maya + queues format), but the model runs inside this process with
Hugging Face transformers instead of a vLLM server: fewer moving parts, nothing to hang.

    CTR_HF_BASE=Qwen/Qwen2.5-1.5B-Instruct CTR_HF_ADAPTER=adapter_15b \
    python -m ctr.run --split dev --drafter streams.train_it.hf_llm:draft --name my-run

CTR_HF_ADAPTER empty = the untrained base model (zero-shot).
"""
from __future__ import annotations

import os

import streams.train_it.lists_llm as L

_model = _tok = None


def _load():
    global _model, _tok
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = os.environ["CTR_HF_BASE"]
    adapter = os.environ.get("CTR_HF_ADAPTER", "")
    _tok = AutoTokenizer.from_pretrained(base)
    try:
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16)
    m = m.to("cuda")
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.eval()
    _model = m


def hf_chat(system, prompt, schema=None):
    import torch
    if _model is None:
        _load()
    text = _tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                    tokenize=False, add_generation_prompt=True)
    enc = _tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = _model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=_tok.eos_token_id)
    gen = out[0, enc["input_ids"].shape[1]:]
    return _tok.decode(gen, skip_special_tokens=True), int(enc["input_ids"].shape[1]), int(gen.shape[0])


L.chat = hf_chat   # lists_llm.draft builds the prompt, checks the answer and falls back to Maya
draft = L.draft
