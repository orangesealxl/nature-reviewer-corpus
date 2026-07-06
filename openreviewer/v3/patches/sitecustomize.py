"""
OpenReviewer — Liger LCE patch + GH200 unified memory allocator

Injected via PYTHONPATH so every torchrun worker applies this at startup,
BEFORE transformers loads or AutoModel instantiates the model.

Patches applied:
 1. Liger FusedLinearCrossEntropy (LCE) — replaces Qwen3_5MoeForCausalLM.forward
    with lce_forward, which computes cross-entropy in chunks against lm_head
    weights directly, never materialising the full (seq_len × vocab_size) logit
    tensor.  Without this, a single 16k-token sequence produces a
    16384 × 152064 × 2 byte = ~4.7 GB tensor — OOM at batch > 1 or long seqs.

    FIX vs previous version: lce_forward's skip_logits flag defaults to
    (self.training AND labels is not None).  During eval this is False, so the
    original code falls back to the full-logit path → OOM.  We wrap forward to
    force skip_logits=True whenever labels are present, including during eval.
    Eval loss (perplexity) is computed correctly via the chunked path; logits
    are None in the output but unused by SWIFT's Seq2SeqTrainer eval loop.

 2. GH200 NVLink-C2C unified memory allocator — replaces PyTorch's caching
    CUDA allocator with one backed by cudaMallocManaged.  On GH200, when GPU
    HBM fills, CUDA's UVM driver migrates pages to the Grace CPU's 480 GB
    LPDDR5X over NVLink-C2C (~900 GB/s), preventing OOM instead of crashing.
    The .so is compiled from v3/patches/gh200_allocator.cu targeting sm_90.
"""
import os
import sys

# ── 1. GH200 unified memory allocator ─────────────────────────────────────────
# Set GH200_UMA_DISABLED=1 to skip (cudaMallocManaged ~10x slower than cudaMalloc
# for training; the LCE patch alone is sufficient to prevent OOM in most cases).
_ALLOC_SO = os.path.join(os.path.dirname(__file__), "gh200_allocator.so")

try:
    if os.environ.get("GH200_UMA_DISABLED") == "1":
        raise RuntimeError("GH200_UMA_DISABLED=1 — skipping allocator")
    import torch
    from torch.cuda import memory as _cuda_mem

    _allocator = _cuda_mem.CUDAPluggableAllocator(_ALLOC_SO, "gh200_malloc", "gh200_free")
    _cuda_mem.change_current_allocator(_allocator)

    # CUDAPluggableAllocator does not implement getDeviceStats, which transformers'
    # caching_allocator_warmup queries via torch._C._cuda_memoryStats.  Patch it to
    # return an empty dict rather than crashing.
    _orig_memstats = _cuda_mem.memory_stats_as_nested_dict

    def _safe_memory_stats_as_nested_dict(device=None):
        try:
            return _orig_memstats(device)
        except RuntimeError:
            return {}

    _cuda_mem.memory_stats_as_nested_dict = _safe_memory_stats_as_nested_dict

    # Also patch memory_stats which many libraries call
    _orig_ms = _cuda_mem.memory_stats

    def _safe_memory_stats(device=None):
        try:
            return _orig_ms(device)
        except RuntimeError:
            return {}

    _cuda_mem.memory_stats = _safe_memory_stats

    print(
        "[gh200_alloc] GH200 unified memory allocator enabled — "
        "GPU HBM will overflow to Grace CPU DRAM via NVLink-C2C",
        file=sys.stderr,
        flush=True,
    )
except Exception as exc:
    print(
        f"[gh200_alloc] WARNING: could not enable GH200 UMA ({exc}), "
        "falling back to default PyTorch caching allocator",
        file=sys.stderr,
        flush=True,
    )

# ── 2. Liger FusedLinearCrossEntropy patch ─────────────────────────────────────
try:
    from liger_kernel.transformers.model.qwen3_moe import lce_forward as _lce_forward
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM,
    )

    def _lce_forward_always_chunked(self, *args, **kwargs):
        """
        Wrapper that forces skip_logits=True whenever labels are supplied.

        lce_forward sets skip_logits = self.training AND (labels is not None).
        During evaluation self.training=False so skip_logits becomes False and
        the full (seq_len × vocab_size) logit tensor is materialised → OOM.
        This wrapper overrides that decision: chunked CE is used for loss
        computation in both training and eval passes.
        """
        if kwargs.get("skip_logits") is None:
            # Check positional or keyword labels argument
            labels = kwargs.get("labels")
            if labels is None and len(args) > 5:
                labels = args[5]  # labels is the 6th positional parameter
            if labels is not None:
                kwargs["skip_logits"] = True
        return _lce_forward(self, *args, **kwargs)

    Qwen3_5MoeForCausalLM.forward = _lce_forward_always_chunked
    print(
        "[lce_patch] Applied Liger FusedLinearCrossEntropy to Qwen3_5MoeForCausalLM — "
        "chunked logits for both train and eval, no OOM",
        file=sys.stderr,
        flush=True,
    )
except Exception as exc:
    print(
        f"[lce_patch] WARNING: patch failed ({exc}), training will proceed WITHOUT Liger LCE",
        file=sys.stderr,
        flush=True,
    )
