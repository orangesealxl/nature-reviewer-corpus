"""
Diagnostic script to test model loading step-by-step.
Run on gh152: CUDA_VISIBLE_DEVICES=0 python diag_load.py 2>&1 | tee /projects/bgjc/cjiang1/OpenReviewer/logs/diag_load2.log
"""
import os
import sys
import traceback

# Limit to GPU 0 only — interactive cgroup has ~64GB RAM limit.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

MODEL = "/projects/bgjc/cjiang1/OpenReviewer/models/Qwen3.5-35B-A3B"

print("[1] Testing bitsandbytes import...", flush=True)
try:
    import bitsandbytes as bnb
    print(f"    bitsandbytes {bnb.__version__} OK", flush=True)
except Exception as e:
    print(f"    FAILED: {e}", flush=True)
    sys.exit(1)

print("[2] Testing torch + CUDA...", flush=True)
try:
    import torch
    print(f"    torch {torch.__version__}", flush=True)
    n = torch.cuda.device_count()
    print(f"    {n} GPU(s) visible", flush=True)
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"    GPU {i}: {p.name}  {p.total_memory/1024**3:.1f} GB", flush=True)
except Exception as e:
    print(f"    FAILED: {e}", flush=True)
    sys.exit(1)

print("[3] Testing BitsAndBytesConfig...", flush=True)
try:
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    print(f"    BitsAndBytesConfig OK: {bnb_config}", flush=True)
except Exception as e:
    print(f"    FAILED: {e}", flush=True)
    sys.exit(1)

print("[4] Testing AutoConfig from model path...", flush=True)
try:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    print(f"    Model type: {cfg.model_type}", flush=True)
    print(f"    Num layers: {cfg.num_hidden_layers}", flush=True)
    print(f"    Vocab size: {cfg.vocab_size}", flush=True)
    if hasattr(cfg, 'num_experts'):
        print(f"    Num experts: {cfg.num_experts}", flush=True)
    if hasattr(cfg, 'moe_intermediate_size'):
        print(f"    MoE intermediate size: {cfg.moe_intermediate_size}", flush=True)
except Exception as e:
    print(f"    FAILED: {e}", flush=True)
    traceback.print_exc()

print("[5] Testing model loading with 4-bit QLoRA...", flush=True)
try:
    import signal
    import faulthandler
    faulthandler.enable()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("    Loading tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    print(f"    Tokenizer OK, vocab size: {tok.vocab_size}", flush=True)

    print("    Loading model in 4-bit (this may take several minutes)...", flush=True)
    import sys
    sys.stderr.flush()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"    Model loaded successfully!", flush=True)
    print(f"    dtype: {model.dtype}", flush=True)
    print(f"    device: {model.device}", flush=True)

    # Check memory
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.memory_allocated(i) / 1024**3
        print(f"    GPU {i} memory allocated: {mem:.2f} GB", flush=True)

except Exception as e:
    print(f"    FAILED: {e}", flush=True)
    traceback.print_exc(file=sys.stdout)
    sys.exit(1)

print("[DONE] All tests passed!", flush=True)
