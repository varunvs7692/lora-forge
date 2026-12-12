# LoRA Forge — Fine-Tuning, Forgetting & Quantization Benchmark

- **Learned BPE Vocab Size:** `313` tokens

| Model Arm | Trainable Params | Size (KB) | Train (s) | JSON Valid | Tool Acc | General Retention | Mean TTFT (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Model (General Pretrained) | 0 (0.0%) | 1543.8 | 1.69 | 20.0% | 0.0% | 100.0% | 2.18 | 525.9 |
| Full Fine-Tune (No Replay) | 392,544 (100.0%) | 1543.8 | 3.29 | 100.0% | 100.0% | 0.0% | 2.44 | 531.5 |
| LoRA All-Linear (r=8, No Replay) | 43,776 (10.0%) | 1543.8 | 4.93 | 100.0% | 100.0% | 0.0% | 5.02 | 353.8 |
| LoRA All-Linear (r=8 + Replay Mix, FP32) | 43,776 (10.0%) | 1543.8 | 10.02 | 100.0% | 100.0% | 100.0% | 2.21 | 562.4 |
| LoRA Merged + Dynamic INT8 | 43,776 (10.0%) | 499.9 | 0.00 | 100.0% | 100.0% | 100.0% | 6.58 | 185.4 |

## KV-Cache Autoregressive Speedup

| Decode Mode | Prompt Tokens | Generated | Total (ms) | Throughput (tok/s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Without KV-Cache (Recompute) | 49 | 48 | 146.65 | 327.3 | 1.00x |
| With KV-Cache (Incremental) | 49 | 48 | 76.16 | 630.3 | **1.93x** |

## Real HuggingFace GRPO & Self-Speculative Post-Training

| Arm | Initial / Final Reward | Valid JSON | Exact Greedy Match | Target Forward Passes | Acceptance |
|---|---:|---:|---:|---:|---:|
| HF SmolLM2-135M GRPO (12 steps) | 0.000 / 0.875 | 0.0% / 100.0% | — | — | — |
| Self-Speculative (22/30 draft/target layers, gamma=4) | — | — | 100.0% | 4 for 16 tokens | 100.0% |
