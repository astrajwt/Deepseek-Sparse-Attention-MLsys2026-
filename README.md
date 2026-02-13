# DeepSeek Sparse Attention - FlashInfer AI Kernel Contest @ MLSys 2026
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Contest](https://img.shields.io/badge/MLSys-2026-red)](https://mlsys.org/)
[![GPU](https://img.shields.io/badge/NVIDIA-B200-green)](https://www.nvidia.com/)

**Team**: 6:46:874 (Xiaomi Ev)  
**Track**: Gated Delta Net Optimization  
**Hardware Target**: DeepSeek Sparse Attention 
High-performance GPU kernel for **DeepSeek-V3.2 Native Sparse Attention (DSA)** with sparse TopK KV cache selection on NVIDIA Blackwell GPUs.

**Challenge:** [dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64](https://bench.flashinfer.ai/kernels/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64?p=0.95)

---

## Problem Description

Batched Native Sparse Attention (DSA) with sparse TopK KV cache selection, captured from DeepSeek-V3.2 with tensor parallel size 8.

The kernel computes multi-head attention where each token attends only to a sparse subset (TopK=2048) of KV cache entries selected via `sparse_indices`, using separate compressed KV (`ckv`) and key positional encoding (`kpe`) components.

### Fixed Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `num_qo_heads` | 16 | Number of query/output heads |
| `head_dim_ckv` | 512 | Compressed KV head dimension |
| `head_dim_kpe` | 64 | Key positional encoding dimension |
| `page_size` | 64 | KV cache page size |
| `topk` | 2048 | Number of selected KV entries per token |

### Variable Parameters

| Parameter | Description |
|-----------|-------------|
| `num_tokens` | Batch of tokens (variable) |
| `num_pages` | Number of KV cache pages (variable) |

### Tensor Specifications

**Inputs:**

| Name | Dtype | Shape |
|------|-------|-------|
| `q_nope` | bfloat16 | `[num_tokens, num_qo_heads, head_dim_ckv]` |
| `q_pe` | bfloat16 | `[num_tokens, num_qo_heads, head_dim_kpe]` |
| `ckv_cache` | bfloat16 | `[num_pages, page_size, head_dim_ckv]` |
| `kpe_cache` | bfloat16 | `[num_pages, page_size, head_dim_kpe]` |
| `sparse_indices` | int32 | `[num_tokens, topk]` |
| `sm_scale` | float32 | scalar |

**Outputs:**

| Name | Dtype | Shape |
|------|-------|-------|
| `output` | bfloat16 | `[num_tokens, num_qo_heads, head_dim_ckv]` |
| `lse` | float32 | `[num_tokens, num_qo_heads]` |

### Kernel Semantics

```
For each token t:
  1. Gather valid KV entries using sparse_indices[t] (skip entries where index == -1)
  2. Compute attention logits: logits = (q_nope[t] @ Kc.T) + (q_pe[t] @ Kp.T)
  3. Scale: logits_scaled = logits * sm_scale
  4. Compute log-sum-exp (base 2): lse[t] = logsumexp(logits_scaled) / log(2)
  5. Compute attention weights: attn = softmax(logits_scaled)
  6. Compute output: output[t] = attn @ Kc
```

## Getting Started

### 1. Install Dependencies

```bash
conda create -n fi-bench python=3.12
conda activate fi-bench
pip install flashinfer-bench modal
```

### 2. Download the TraceSet

```bash
git lfs install
git clone https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest
export FIB_DATASET_PATH=/path/to/mlsys26-contest
```

### 3. Configure Your Solution

Edit `config.toml` with your team info. The track is pre-configured to `sparse_attention`.

### 4. Implement Your Kernel

**For Triton:** Edit `solution/triton/kernel.py`

**For CUDA:** Edit `solution/cuda/kernel.cu` and `solution/cuda/binding.py`

## Development Workflow

### Pack Your Solution

```bash
python scripts/pack_solution.py
```

### Run Local Benchmarks

```bash
python scripts/run_local.py
```

### Run Cloud Benchmarks (Modal B200)

**One-time setup:**

```bash
modal setup
modal volume create flashinfer-trace
modal volume put flashinfer-trace /path/to/flashinfer-trace
```

**Run benchmark:**

```bash
modal run scripts/run_modal.py
```

## Submission

1. Ensure your implementation is complete and tested
2. Run `python scripts/pack_solution.py` to generate `solution.json`
3. Commit and push your changes
4. Tag your commit for evaluation (e.g., `git tag submission-v1`)

## Project Structure

```
Deepseek-Sparse-Attention-MLsys2026-/
├── README.md                    # This file
├── config.toml                  # Track configuration
├── reference/
│   └── reference.py             # Reference implementation (for understanding)
├── solution/
│   ├── triton/
│   │   └── kernel.py            # Your Triton kernel (edit this)
│   └── cuda/
│       ├── kernel.cu            # Your CUDA kernel (edit this)
│       └── binding.py           # TVM FFI bindings (edit this)
├── scripts/
│   ├── pack_solution.py         # Pack source files into solution.json
│   ├── run_local.py             # Local benchmark runner
│   └── run_modal.py             # Modal cloud benchmark runner
└── images/                      # Logos
```

## Resources

- [FlashInfer-Bench](https://github.com/flashinfer-ai/flashinfer-bench) - Official evaluation framework
- [FlashInfer-Bench Starter Kit](https://github.com/flashinfer-ai/flashinfer-bench-starter-kit) - Template repository
- [Competition Dataset](https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest) - TraceSet dataset
- [Kernel Definition](https://bench.flashinfer.ai/kernels/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64?p=0.95) - Full kernel specification
- [FlashInfer-Trace Format](https://bench.flashinfer.ai/docs/flashinfer-trace) - Data format docs
