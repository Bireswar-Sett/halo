# Nemotron 3.5 Lightning: reduce Mamba chunk-scan intermediate expansion

**Track:** `opt-nemotron`
**Team lead:** `@Bireswar-Sett`
**Candidate commit:** `a895a27eb198cc912acd731ee2fa70556aaa923d`
**Base commit:** `f46dfdbb0bd1217101ed308fd449485d0602d01e`
**Public fork branch:** `opt-nemotron-ep4`

## Summary

This submission optimizes the Nemotron-H Mamba chunk-scan diagonal contraction in Halo. The original path expanded a group-wise coefficient tensor across every head with `repeat_interleave` before the contraction. The candidate keeps the contraction in grouped-head layout and removes that explicit repeated coefficient tensor.

The change is deliberately narrow: it is a PyTorch-level contraction/layout optimization, **not** a fused CUDA or Triton kernel. The resulting diagonal intermediate is still materialized; the optimization removes the explicit per-head coefficient expansion.

## Correctness and tests

- CPU suite: **66 passed**, 22 warnings.
- Focused Mamba scan parity checks compared outputs, final state and gradients. Recorded microbenchmark parity checks showed zero maximum absolute difference for the checked tensors.
- Halo's SFT entry point applies the Nemotron-H family patch through `apply_family_patches()` before training.
- The benchmark preflight confirmed four NVIDIA H200 GPUs, NVLink connectivity between all GPU pairs, and CUDA P2P availability.

## Performance evaluation

**Evaluation setup:** 4× NVIDIA H200, single node, EP4, Nemotron 3.5 Lightning LoRA SFT. The competition admin approved EP4 for this entry. All results are explicitly labelled EP4 LoRA and are not represented as the official EP8 full-parameter reference row.

**Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
**Model revision:** `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
**Dataset:** `HuggingFaceH4/ultrachat_200k`, `train_sft`, first 4,096 rows
**Dataset revision:** `8049631c405ae6576f93f445c6b8166f76f5505a`

The planned sweep covers sequence lengths 1K, 2K, 4K, 8K, 16K and 32K. At each length it measures batch 1 and the maximum batch found within up to six batch-size probes, subject to a 49,152-token micro-batch cap.

Each measured implementation/point uses three 25-step repeats. The first two callback warm-up steps are excluded by Halo's efficiency callback. Throughput is reported as `avg_tokens_per_second` (unique tokens/s/GPU). The table reports the median throughput across the three repeats for each implementation. Peak memory is the median reported training peak allocated memory across those repeats.

### Measured results

| Sequence | Batch | Baseline tokens/s/GPU | Candidate tokens/s/GPU | Gain | Baseline peak GiB | Candidate peak GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 2,181 | 2,291 | **+5.04%** | 21.17 | 21.14 |
| 1K | 32 (max found) | 7,049 | 7,373 | **+4.60%** | 57.29 | 56.41 |
| 2K | 1 | 3,951 | 4,078 | **+3.21%** | 22.37 | 22.32 |
| 2K | 20 (max found) | 7,047 | 7,389 | **+4.85%** | 70.98 | 69.58 |

### Aggregate

- Completed comparable points: **4 / 12**
- Geometric-mean speedup across the four completed paired points: **1.04424×**
- Geometric-mean throughput improvement: **+4.42%**
- Peak allocated memory was lower for the candidate at all four completed points.

The geometric mean is calculated from the four measured point speedups only. This is a **partial sweep**, not a claim of 12/12 completion. Unmeasured points are excluded from the aggregate.

Smoke-test measurements and batch-size probes are not included in the paired comparison results.

## Reproduction

From a clean checkout of this public branch, with Hugging Face CLI authentication and access to a four-H200 Hugging Face Jobs flavor:

```bash
REPO="$PWD" bash competition/reproduce_ep4_h200.sh
