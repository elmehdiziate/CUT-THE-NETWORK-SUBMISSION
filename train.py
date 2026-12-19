"""LoRA fine-tune (TRL SFT, chat format, loss on the answer only), with a wall-clock limit.
    python train.py <data.jsonl> <model> <max_steps> <time_limit_hours> <out_dir>
"""
import json, sys, time
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

try:
    import trl.kernels.chunked_logprob as _ck
    if torch.cuda.get_device_capability()[0] < 8:
        _ck._MM_OUT_DTYPE = False  # needed on T4
except ImportError:
    pass

DATA, MODEL, STEPS, LIMIT_H, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
T0 = time.time()


class TimeLimit(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if time.time() - T0 > LIMIT_H * 3600:
            print(f"time limit reached at step {state.global_step}: stopping and saving")
            control.should_training_stop = True


bf16 = torch.cuda.is_bf16_supported()
ds = load_dataset("json", data_files=DATA)["train"]
ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "completion")]).shuffle(seed=0)
cfg = SFTConfig(output_dir="ckpt_" + OUT, per_device_train_batch_size=1, gradient_accumulation_steps=8,
                max_steps=STEPS, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=10,
                logging_steps=10, max_length=2048, save_strategy="no",
                bf16=bf16, fp16=not bf16, gradient_checkpointing=True, completion_only_loss=True, report_to=[],
                model_init_kwargs={"dtype": torch.bfloat16 if bf16 else torch.float16})
peft = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
trainer = SFTTrainer(model=MODEL, train_dataset=ds, args=cfg, peft_config=peft, callbacks=[TimeLimit()])
trainer.train()
hours = (time.time() - T0) / 3600
trainer.save_model(OUT)
json.dump(trainer.state.log_history, open(f"{OUT}/log_history.json", "w"), indent=1)
info = {"run": OUT, "gpu": torch.cuda.get_device_name(0), "train_gpu_hours": round(hours, 3),
        "steps_done": trainer.state.global_step, "examples_seen": trainer.state.global_step * 8,
        "data": DATA, "model": MODEL, "licence": "Apache-2.0", "method": "LoRA r16 all-linear, SFT on answer tokens"}
json.dump(info, open(f"{OUT}/train_info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
