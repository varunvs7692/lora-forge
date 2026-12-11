# LoRA Forge — PyTorch LLM Internals, LoRA Adaptation & INT8 Quantization

First-principles implementation of modern decoder-only LLM internals and fine-tuning mechanics in pure PyTorch (`torch`), with zero `peft`/`transformers` magic wrappers.

## Architecture & Internals Implemented

```mermaid
flowchart LR
    T[Raw Text] --> BPE[First-Principles BPE Tokenizer<br/>Trained Merge Ranks + Special Tokens]
    BPE --> EMB[Token Embeddings]
    EMB --> BLK[3x Decoder Blocks<br/>RMSNorm -> RoPE Causal Attn + KV-Cache -> SwiGLU]
    BLK --> LORA[LoRALinear Injection<br/>W0 Frozen + alpha/r * B * A]
    LORA --> MRG[Zero-Overhead Weight Merge<br/>W = W0 + alpha/r * B @ A]
    MRG --> INT8[Dynamic INT8 Quantization<br/>3.09x Model Size Reduction]
```

### Core Modules
- **Byte-Pair Encoding Tokenizer** ([`tokenizer.py`](src/lora_forge/tokenizer.py)): Trains subword merge rules from scratch, tracks merge ranks, and serializes/loads vocabularies with `<pad>`, `<bos>`, `<eos>`, `<sep>`, `<unk>`.
- **LLaMA-style Transformer + KV-Cache** ([`model.py`](src/lora_forge/model.py)): `RMSNorm`, Rotary Position Embeddings (`RoPE`), `CausalSelfAttention` with explicit `past_kv` tensor caching, and `SwiGLU` feed-forward blocks.
- **LoRA Layer + Exact Merge** ([`lora.py`](src/lora_forge/lora.py)): Freezes base weights, injects trainable rank-$r$ `A` (Kaiming) & `B` (zero-init) matrices into all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), saves adapter-only checkpoints, and algebraically folds $\Delta W$ into `nn.Linear` (verified equivalent to `< 1e-5` logit tolerance).
- **Instruction-Masked Trainer** ([`trainer.py`](src/lora_forge/trainer.py)): Masks prompt tokens with `ignore_index=-100` so cross-entropy optimizes strictly over assistant tool-call tokens.
- **DPO & GRPO (RLVR) Post-Training** ([`post_train.py`](src/lora_forge/post_train.py)): Direct Preference Optimization against a frozen $\pi_{\text{ref}}$ (`beta=0.2`), plus Group Relative Policy Optimization using verifiable JSON/tool programmatic rewards and KL regularization.
- **Exact Speculative Decoding** ([`speculative.py`](src/lora_forge/speculative.py)): 1-layer draft model proposes $\gamma=4$ tokens verified in a single parallel target forward pass with KV-cache rollback, guaranteeing exact target greedy equivalence.
- **GQA & Paged KV-Cache Allocator** ([`paged_kv.py`](src/lora_forge/paged_kv.py)): Grouped-Query Attention (`n_heads=8, n_kv_heads=2`) paired with vLLM-style physical block page tables eliminating contiguous KV pre-allocation waste.
- **Sparse Mixture-of-Experts (MoE)** ([`moe.py`](src/lora_forge/moe.py)): Token-choice Top-2 gating layer with Switch Transformer load-balancing auxiliary loss and utilization diagnostics.
- **Real HuggingFace Pretrained `SmolLM2-135M-Instruct` LoRA (`hf-lora`)** ([`hf_lora.py`](src/lora_forge/hf_lora.py)): Injects custom `LoRALinear` adapters directly into `HuggingFaceTB/SmolLM2-135M-Instruct` (`134,975,808` params, `0.34%` trainable LoRA params), trains on structured tool-calling outputs, merges weights in-place back into base `nn.Linear` layers, and compares base vs merged generations.
- **4-Bit NormalFloat (`NF4`) Block-Wise Quantization** ([`nf4.py`](src/lora_forge/nf4.py)): Exact 16-level Dettmers NF4 quantile codebook, nibble packing into `uint8`, and FP16 block absmax rescaling implemented from scratch.
- **Dynamic INT8 Quantization & Serving API** ([`quantize.py`](src/lora_forge/quantize.py), [`api.py`](src/lora_forge/api.py)).

## Measured Benchmark Results (CPU Execution, Seed 42)

Observed via `python -m lora_forge.cli bench --out BENCHMARK.md` (`313` BPE vocab, `392,544` total parameters):

| Model Arm | Trainable Params | Size (KB) | Train (s) | JSON Valid | Tool Acc | General Retention | Mean TTFT (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Model (General Pretrained) | 0 (0.0%) | 1543.8 | 1.94 | 20.0% | 0.0% | 100.0% | 2.53 | 457.1 |
| Full Fine-Tune (No Replay) | 392,544 (100.0%) | 1543.8 | 3.38 | 100.0% | 100.0% | 0.0% | 2.56 | 486.8 |
| LoRA All-Linear (`r=8`, No Replay) | 43,776 (10.0%) | 1543.8 | 5.52 | 100.0% | 100.0% | 0.0% | 2.69 | 485.9 |
| LoRA All-Linear (`r=8` + Replay Mix, FP32) | 43,776 (10.0%) | 1543.8 | 14.35 | 100.0% | 100.0% | 100.0% | 2.93 | 406.8 |
| LoRA Merged + Dynamic INT8 | 43,776 (10.0%) | 499.9 | 0.00 | 100.0% | 100.0% | 100.0% | 8.55 | 142.5 |

### KV-Cache Autoregressive Throughput (49 Prompt + 48 Generated Tokens)

| Decode Mode | Prompt Tokens | Generated | Total (ms) | Throughput (tok/s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Without KV-Cache (Recompute) | 49 | 48 | 197.56 | 243.0 | 1.00x |
| With KV-Cache (Incremental) | 49 | 48 | 109.95 | 436.6 | **1.80x** |

### Key Engineering Findings
1. **Catastrophic Forgetting Affects LoRA Too (`0.0% -> 100.0%` Retention)**: Without general replay examples, both Full FT and LoRA (`10.0%` trainable parameters) achieved `100.0%` tool accuracy while dropping general task retention from `100.0%` to `0.0%`. Mixing replay examples restored `100.0%` general retention alongside `100.0%` JSON tool accuracy.
2. **INT8 Size vs Small-Matrix Overhead**: Dynamic `qint8` quantization reduced serialized model footprint by **3.09x** (`1543.8 KB -> 499.9 KB`) with **zero accuracy loss** (`100.0%`), while illuminating why dynamic per-token activation quantization is slower on tiny `96-dim` CPU GEMMs (`406.8 -> 142.5 tok/s`) versus large memory-bandwidth-bound models.
3. **Incremental KV-Cache**: Eliminating redundant key/value recomputation yielded a **1.80x** decode speedup while matching full-recompute logits bit-for-bit in tests.
4. **DPO, GRPO & Speculative Decoding (`loraforge post-train`)**:
   - **DPO**: `final_loss=0.2955`, `reward_margin=3.3971`, **`preference_acc=92.9%`**.
   - **GRPO (RLVR)**: `final_mean_reward=1.0` across 8 policy steps with verifiable JSON+tool rewards.
   - **Speculative Decoding ($\gamma=4$)**: `acceptance_rate=55.6%`, **`2.33 tokens / target forward pass`** (7 tokens in 3 target passes) with exact output match.
5. **Architecture Internals (`loraforge arch-bench`, 11/11 tests passing)**:
   - **GQA + Paged KV-Cache**: **4.0x** KV-head projection reduction + **12.8x** paged memory savings (`10,240 B` vs `131,072 B` contiguous max, `10.0%` fragmentation).
   - **Sparse Top-2 MoE**: `aux_loss=1.00282`, balanced expert routing `[0.2917, 0.25, 0.2083, 0.25]` (`1.4x` max/min ratio).
   - **4-Bit NF4 Block Quantization**: **7.11x** compression (`1,048,576 B -> 147,456 B`) at **`0.996166` cosine similarity** (`RMSE=0.001749`).

6. **Real Pretrained `HuggingFaceTB/SmolLM2-135M-Instruct` LoRA (`python run.py hf-lora --steps 6`)**:
   - **Parameter Efficiency:** **460,800** trainable LoRA parameters out of **134,975,808** (**0.34%**)
   - **Training Loss:** Drops from **`3.45`** to **`0.0324`** in **`13.93s`** (CPU `float32`)
   - **Generation After Merge:** Base outputs unstructured prose (`The auth-svc service is a service`); merged LoRA emits exact JSON `{"tool":"search_logs","svc":"auth-svc","lvl":"error"}`

## Quickstart

```bash
cd lora-forge
ruff check src tests
mypy src
pytest -v
python run.py bench --out BENCHMARK.md
python run.py post-train
python run.py arch-bench
python run.py hf-lora --steps 6
python run.py serve --port 8002
```
