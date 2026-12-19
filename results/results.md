| system | tested on | human context | tasks | right first time | approved within 2 tries | approved within 6 tries | mean correction rounds | prompt tokens per call | model calls per task |
|---|---|---|---|---|---|---|---|---|---|
| Rules-only floor | dev | off | 240 | 30.8% | 30.8% | 30.8% | 4.15 |  |  |
| Maya staffing start | dev | off | 240 | 30.8% | 30.8% | 30.8% | 4.15 |  |  |
| Maya staffing start | dev | on | 240 | 42.5% | 42.5% | 42.5% | 3.45 |  |  |
| Maya staffing start | dev | full | 240 | 46.2% | 46.2% | 46.2% | 3.23 |  |  |
| Format ceiling (oracle reads the prompt) | dev | off | 240 | 60.8% | 60.8% | 60.8% | 2.35 |  |  |
| Format ceiling (oracle reads the prompt) | dev | on | 240 | 89.2% | 89.2% | 89.2% | 0.65 |  |  |
| Format ceiling (oracle reads the prompt) | dev | full | 240 | 100.0% | 100.0% | 100.0% | 0.00 |  |  |
| Maya staffing start | validation (6 held-out train desks) | full | 240 | 55.0% | 55.0% | 55.0% | 2.70 |  |  |
| Format ceiling (oracle reads the prompt) | validation (6 held-out train desks) | full | 240 | 100.0% | 100.0% | 100.0% | 0.00 |  |  |
| Ours: Qwen2.5-1.5B-Instruct + LoRA, queues format | validation (6 held-out train desks) | full | 240 | 99.6% | 99.6% | 99.6% | 0.03 | 944 | 0.86 |
| Ours: Qwen2.5-1.5B-Instruct + LoRA, queues format | dev | full | 240 | 99.6% | 99.6% | 99.6% | 0.03 | 998 | 0.83 |
| Ours: Qwen2.5-1.5B-Instruct + LoRA, queues format | dev | on | 240 | 88.8% | 88.8% | 88.8% | 0.68 | 1011 | 1.37 |
| Ours: Qwen2.5-1.5B-Instruct + LoRA, queues format | dev | off | 240 | 60.8% | 60.8% | 60.8% | 2.35 | 1063 | 2.8 |
| Qwen2.5-1.5B-Instruct untrained (zero-shot) | dev | full | 240 | 58.3% | 64.2% | 64.2% | 2.21 | 1044 | 2.66 |
| Ours: Qwen2.5-0.5B-Instruct + LoRA, queues format | validation (6 held-out train desks) | full | 240 | 97.5% | 97.5% | 97.5% | 0.15 | 947 | 0.96 |
| Ours: Qwen2.5-0.5B-Instruct + LoRA, queues format | dev | full | 240 | 85.0% | 87.1% | 87.1% | 0.80 | 1009 | 1.48 |
| Ours: Qwen2.5-0.5B-Instruct + LoRA, queues format | dev | on | 240 | 75.0% | 77.1% | 77.1% | 1.40 | 1016 | 1.98 |
| Ours: Qwen2.5-0.5B-Instruct + LoRA, queues format | dev | off | 240 | 54.2% | 55.0% | 55.0% | 2.71 | 1065 | 3.1 |
| Qwen2.5-0.5B-Instruct untrained (zero-shot) | dev | full | 240 | 47.1% | 48.8% | 48.8% | 3.09 | 1034 | 3.39 |
