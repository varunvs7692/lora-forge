# LoRA Forge — Fine-Tuning, Forgetting & Quantization Benchmark

- **Learned BPE Vocab Size:** `313` tokens

| Model Arm | Trainable Params | Size (KB) | Train (s) | JSON Valid | Tool Acc | General Retention | Mean TTFT (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Model (General Pretrained) | 0 (0.0%) | 1543.8 | 1.94 | 20.0% | 0.0% | 100.0% | 2.53 | 457.1 |
| Full Fine-Tune (No Replay) | 392,544 (100.0%) | 1543.8 | 3.38 | 100.0% | 100.0% | 0.0% | 2.56 | 486.8 |
| LoRA All-Linear (r=8, No Replay) | 43,776 (10.0%) | 1543.8 | 5.52 | 100.0% | 100.0% | 0.0% | 2.69 | 485.9 |
| LoRA All-Linear (r=8 + Replay Mix, FP32) | 43,776 (10.0%) | 1543.8 | 14.35 | 100.0% | 100.0% | 100.0% | 2.93 | 406.8 |
| LoRA Merged + Dynamic INT8 | 43,776 (10.0%) | 499.9 | 0.00 | 100.0% | 100.0% | 100.0% | 8.55 | 142.5 |

## KV-Cache Autoregressive Speedup

| Decode Mode | Prompt Tokens | Generated | Total (ms) | Throughput (tok/s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Without KV-Cache (Recompute) | 49 | 48 | 197.56 | 243.0 | 1.00x |
| With KV-Cache (Incremental) | 49 | 48 | 109.95 | 436.6 | **1.80x** |
