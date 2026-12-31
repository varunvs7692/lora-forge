# LoRA Forge — FlashAttention-2, Continuous Batching, DoRA, QLoRA & RLVR

[![CI](https://github.com/varunvs7692/lora-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/varunvs7692/lora-forge/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/varunvs7692/lora-forge/blob/main/notebooks/colab_research_gpu.ipynb)

![Live LoRA Ablation Matrix, FlashAttention-2 & Continuous Batching Console](docs/console_llm.png)

First-principles implementation of modern decoder-only LLM training and serving internals in PyTorch (`torch`): **FlashAttention-2 Online Softmax**, **Iteration-Level Continuous Batching + Prefix KV-Cache**, **DoRA (ICML 2024)**, **4-Bit Packed `NF4QLoRALinear`**, **HF Layer-Skip Self-Speculative Decoding**, **Verifiable-Reward GRPO**, **GPU QLoRA HuggingFace Hub Trainer** ([`scripts/train_gpu_qlora_hub.py`](scripts/train_gpu_qlora_hub.py)), and **Prometheus `/metrics` + Bearer Auth + Rate Limiting** ([`ops_middleware.py`](src/lora_forge/ops_middleware.py)).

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
- **FlashAttention-2 Online-Softmax Kernel (`flash-serve`)** ([`flash_attn.py`](src/lora_forge/flash_attn.py)): Tiled Q/KV block loop computing exact online softmax (`m_i`, `l_i`, `O_i`) without materializing the $O(N^2)$ attention matrix (`3.576e-7` max diff vs PyTorch SDPA, `64.0x` buffer reduction at `seq_len=256`).
- **Iteration-Level Continuous Batching & Prefix KV-Cache** ([`serving_engine.py`](src/lora_forge/serving_engine.py)): Dynamic mid-batch admission on EOS + hashed prefix block cache eliminating `55.71%` padding overhead (`2.26x` fewer token forward ops, `75.0%` prefix cache hit rate).
- **DoRA (ICML 2024) & Real 4-Bit NF4 QLoRA + Unseen Eval Split** ([`dora_qlora.py`](src/lora_forge/dora_qlora.py), [`hf_lora.py`](src/lora_forge/hf_lora.py)): Weight-Decomposed Low-Rank Adaptation (`DoRALinear`) + frozen packed uint8 `NF4QLoRALinear` evaluated on a zero-overlap 20-train / 8-unseen microservice JSON extraction benchmark (`base 0% -> 100%` unseen JSON valid, `66.7%` unseen exact match, `427.88 MB` NF4 QLoRA RAM vs `514.89 MB` LoRA).
- **HF Layer-Skip Self-Speculative Decoding & SFT-Assisted GRPO** ([`hf_post_train.py`](src/lora_forge/hf_post_train.py)): `22/30`-layer (`3.03%` acceptance, `1.111 tok/pass`) vs `24/30`-layer (`14.58%` acceptance, `1.538 tok/pass`) early-exit drafting on real `SmolLM2-135M-Instruct` (both `100%` exact greedy match; see [`BENCHMARK.md`](BENCHMARK.md)) + SFT-assisted HF GRPO loop (`g == 0` gold rollout injection + `0.1 * teacher_loss` NLL term; pure-RL ablation available via `pure_rl=True`).
- **4-Bit NormalFloat (`NF4`) Block-Wise Quantization** ([`nf4.py`](src/lora_forge/nf4.py)): Exact 16-level Dettmers NF4 quantile codebook, nibble packing into `uint8`, and FP16 block absmax rescaling implemented from scratch.
- **Dynamic INT8 Quantization & Serving API** ([`quantize.py`](src/lora_forge/quantize.py), [`api.py`](src/lora_forge/api.py)).

## Measured Benchmark Results (CPU Execution, Seed 42)

Observed via `python -m lora_forge.cli bench --out BENCHMARK.md` (`313` BPE vocab, `392,544` total parameters; wall-clock CPU timings vary slightly between runs — see [`BENCHMARK.md`](BENCHMARK.md) for the latest snapshot):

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
5. **Architecture Internals (`loraforge arch-bench`, 15/15 tests passing)**:
   - **GQA + Paged KV-Cache**: **4.0x** KV-head projection reduction + **12.8x** paged memory savings (`10,240 B` vs `131,072 B` contiguous max, `10.0%` fragmentation).
   - **Sparse Top-2 MoE**: `aux_loss=1.00282`, balanced expert routing `[0.2917, 0.25, 0.2083, 0.25]` (`1.4x` max/min ratio).
   - **4-Bit NF4 Block Quantization**: **7.11x** compression (`1,048,576 B -> 147,456 B`) at **`0.996166` cosine similarity** (`RMSE=0.001749`).

6. **FlashAttention-2, Continuous Batching & Held-Out `SmolLM2-135M` PEFT Ablation (`hf-peft --steps 20`, `flash-serve`, `hf-post-train`)**:
   - **FlashAttention-2 (`seq=256, B_q=B_kv=32`)**: `max_abs_diff = 3.576e-7` vs `F.scaled_dot_product_attention`, **64.0x** attention work buffer reduction (`2,097,152 B -> 32,768 B`).
   - **Continuous Batching + Prefix Cache (`4` staggered requests)**: **`75.0%` prefix hit rate** (`24` prefix tokens reused), **`55.71%` padding waste eliminated** (`140 -> 62` token ops, **`2.26x`** fewer forward ops).
   - **Held-Out Generalization on Unseen Microservices (`SmolLM2-135M-Instruct`, 20 steps):**

| PEFT Method | Trainable Params | Weight RAM | Loss Drop | Unseen JSON Valid | Unseen Exact Match | Train (s) |
|---|---:|---:|---:|---:|---:|---:|
| Base Zero-Shot | 0 (0.00%) | 513.13 MB | — | 0.0% | 0.0% | 0.00 |
| Custom `LoRALinear` (`r=4`) | 460,800 (0.34%) | 514.89 MB | 3.592 -> 0.159 | **100.0%** | **66.7%** | 23.76 |
| Custom `DoRALinear` (ICML 2024) | 506,880 (0.38%) | 515.07 MB | 3.592 -> 0.170 | **100.0%** | **66.7%** | 33.22 |
| Custom `NF4QLoRALinear` (4-bit) | 460,800 (0.42%) | **427.88 MB** | 3.647 -> **0.108** | **100.0%** | **66.7%** | **21.23** |

   - **HF Layer-Skip Self-Speculative (`SmolLM2-135M-Instruct`, prompt=`"Write Python code for fibonacci fib(n)."`, `max_new_tokens=20`, $\gamma=4$):** Depth-monotonic comparison matching [`BENCHMARK.md`](BENCHMARK.md) — `22/30` draft layers achieves `3.03%` acceptance (`2/66`, `18` passes, **`1.111 tok/pass`**), while `24/30` draft layers improves to **`14.58%` acceptance (`7/48`, `13` passes, `1.538 tok/pass`)**, both `100.0%` exact greedy match with the 30-layer model.
   - **Real HF Verifiable-Reward SFT-Assisted GRPO (`SmolLM2-135M-Instruct`, 10 steps):** Seeds group rollout `g == 0` with the valid schema target alongside an auxiliary `0.1 * teacher_loss` stabilizing NLL term (`hf_post_train.py`), climbing **`0.0 -> 0.55` mean reward** and **`0.0% -> 50.0%` valid JSON** (`12` steps in [`BENCHMARK.md`](BENCHMARK.md) reaches `0.875` reward / `100%` valid JSON against frozen reference logits, evaluated on the same 2 training prompts `auth-svc`/`api-gw`).

## Closed-Loop Data Flywheel, Pure-RL GRPO Collapse & Unified GQA+PagedKV

1. **2-Stage Diff-Hunk Flywheel & Execution-Feedback DPO (`loraforge flywheel-dpo`, `forge-agent -> lora-forge`)**: Switching from full-module JSON targets to compact `(search, replace)` diff hunks (`~65` tokens) trained `Stage-1 LoRA SFT` (`6 epochs`) on `8/8` passing `forge-agent` trajectories (`task_01..08`), followed by `24` on-policy sandbox `pytest` rollouts -> `8` execution pairs for `Stage-2 DPO` (`acc=1.0, margin=+1.2593`) evaluated on strictly disjoint `task_09..12` ([`results/flywheel_dpo.json`](results/flywheel_dpo.json)):
   - `Base Diff-Hunk`: NLL `0.6991` (`2.01 PPL`), `25.0%` JSON valid, `0.0%` File Match, `0.0%` AST valid.
   - **`Stage-1 Diff-Hunk SFT`**: NLL `0.4769` (`1.61 PPL`), **`50.0%` JSON valid**, **`50.0%` File Match**, **`25.0%` AST valid** (`task_12_circuit_breaker`), **`0.0%` `pytest` pass rate** (across all 3 arms).
   - **`Stage-2 Vanilla Execution-DPO` (Honest Negative Result)**: NLL improved to `0.4649` (`1.59 PPL`), yet greedy JSON validity collapsed (`50% -> 0%`) due to **DPO likelihood displacement** without an auxiliary SFT-NLL anchor.
2. **GRPO Cold-Start Reward-Shaping Ablation (`loraforge grpo-ablate`, `SmolLM2-135M`, `8 steps, G=4`)**:
   - `pure_rl_sparse`: `0.0 -> 0.0` reward, `KL=0.0000` (collapse) | `pure_rl_dense_shaped`: **`0.0 -> 0.10` reward, `KL=0.0665`** (breaks zero-gradient freeze, `0%` full JSON) | `sft_assisted_grpo`: **`0.0 -> 0.90` reward, `100%` valid JSON** ([`results/grpo_rescue.json`](results/grpo_rescue.json)).
3. **Real Pretraining Compute Scaling Law & Bit-Width Pareto (`scaling-law`, `quant-frontier`)**:
   - **`NanoLLM` Scaling Law ($C = 6ND$):** `76.4K -> 242.6K -> 736.6K` params reduces validation loss by **`84.48%`** (`0.5598 -> 0.0869`, power-law **`α = -0.8255, R² = 0.8749`**; [`results/scaling_law.json`](results/scaling_law.json)).
   - **Precision Frontier (`SmolLM2-135M`, `eval_samples=4`):** `FP32` (`513.13 MB`, `208.80 PPL`, `14.0 tok/s`), `Dynamic-INT8` (`236.64 MB`, `2.17×` reduction, `512.73 PPL`, `9.23 tok/s` outlier sensitivity), **`4-bit-NF4` (`169.75 MB, 3.02×` reduction, `241.64 PPL`, `3.0 tok/s`)** ([`results/precision_frontier.json`](results/precision_frontier.json)).
4. **Unified `NanoLLM` GQA + `PagedKVCache` + Continuous Batching (`loraforge unified-serve`)**: `8Q/2KV` (`4.0×` KV projection reduction), **`16.0×` peak PagedKV memory savings** (`32,768 B` vs `524,288 B` across live concurrent sequences, `12.5%` fragmentation), **`55.71%` padding waste eliminated** (`2.26×` ops reduction, `75.0%` prefix hit rate, `133.4 tok/s` measured on CPU with live per-step `PagedKVCache` block-table append/gather; wall-clock throughput varies by CPU run and reflects eager Python `torch.cat` gather overhead rather than fused CUDA kernels).

## Quickstart

```bash
cd lora-forge
ruff check src tests
mypy src
pytest -v
python run.py bench --out BENCHMARK.md
python run.py flash-serve
python run.py hf-peft --steps 20
python run.py hf-post-train --spec-tokens 20 --grpo-steps 10
python run.py arch-bench
# Export GPU QLoRA HuggingFace Hub Model Card (dry-run verified locally; CUDA BF16 supported on GPU)
python scripts/train_gpu_qlora_hub.py --dry-run --out-dir artifacts/qlora_export

python run.py serve --port 8002
```

### Reusable GitHub Action Serving Check ([`action.yml`](action.yml))
Fail any PR if GQA + `PagedKVCache` memory savings or prefix KV-cache hit rate regresses below your CI floor:

```yaml
jobs:
  serving-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: varunvs7692/lora-forge@main
        with:
          min-paged-savings: '4.0'
          min-prefix-hit-rate: '0.50'
```

## What This Proves / What This Does NOT Prove

| What Is Proven (Verified Locally) | What Is NOT Proven Here |
|---|---|
| Exact mathematical correctness of FlashAttention-2 online softmax (`3.576e-7` max diff vs PyTorch SDPA; educational Python tiling loop, slower than fused C++ SDPA), LoRA/DoRA merge equivalence, GQA + PagedKV allocation, NF4 quantization, DPO/GRPO losses, and speculative decoding (`100%` exact greedy match). | Custom CUDA/Triton kernel throughput speedups on real GPUs — all timings here ran in eager PyTorch on CPU (`NanoLLM` ~`392K` params + `SmolLM2-135M-Instruct`). |
| Held-out generalization (`0% -> 100%` unseen JSON valid / `66.7%` exact match on `hf-peft`, `eval_limit=6` of 8 unseen microservice prompts) and replay mixing restoring `100%` retention; `grpo-ablate` measures SFT-assisted vs Pure-RL collapse honestly (`0.90` SFT-assisted vs `0.10` dense-shaped pure RL vs `0.0` sparse pure RL at 8 steps, `G=4` in [`results/grpo_rescue.json`](results/grpo_rescue.json)). | Unseen generalization of HF GRPO (`run_hf_grpo_rlvr` injects `g == 0` gold rollout + `0.1 * teacher_loss` in default SFT-assisted mode and evaluates on the same 2 training prompts `auth-svc`/`api-gw`), or multi-GPU `7B+` QLoRA runs ([`scripts/train_gpu_qlora_hub.py`](scripts/train_gpu_qlora_hub.py) verified via `--dry-run` on CPU without a CUDA GPU). |
| Live `PagedKVCache` block-table append/gather during decode inside `run_unified_serving_benchmark` (with logit/token equivalence vs contiguous KV-cache and full block reclamation) alongside `PrefixKVBlockCache` + iteration-level admission in `serving_engine.py`. | True fused tensor-batched CUDA PagedAttention kernels: active requests still step sequentially in eager Python, calling `gather_kv` (`torch.cat`) per layer to materialize contiguous K/V tensors for PyTorch attention. |
| Honest small-scale empirical trends (`NanoLLM` `392K` params / `313` vocab, `results/*.json` checked into repo). | Production-scale laws or task pass rates: `scaling_law.json` fits 3 points (`76.4K–736.6K` params, `12,186` tokens), `precision_frontier.json` evaluates `4` samples, and `flywheel_dpo.json` (`8` train / `4` held-out tasks) achieves `0.0%` `pytest` pass rate on all arms (Stage-2 vanilla DPO collapses JSON validity `50% -> 0%`). |

## Attribution, Citation & License

Built and maintained by **Varun Sahu** ([@varunvs7692](https://github.com/varunvs7692)). Licensed under the **[Apache License, Version 2.0](LICENSE)** (see [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff); earlier releases `<= v0.2.0` were distributed under MIT, and `>= v0.2.1` are licensed under Apache-2.0).

If LoRA Forge helps your LLM experiments or serving stack, please keep attribution intact and feel free to embed this optional badge:

```markdown
[![Built with LoRA Forge](https://img.shields.io/badge/built%20with-LoRA%20Forge-6366f1)](https://github.com/varunvs7692/lora-forge)
```

```bibtex
@software{sahu2026loraforge,
  author  = {Sahu, Varun},
  title   = {LoRA Forge},
  year    = {2026--2027},
  version = {0.2.1},
  url     = {https://github.com/varunvs7692/lora-forge}
}
```

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md).
