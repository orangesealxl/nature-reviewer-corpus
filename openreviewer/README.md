# OpenReviewer

A fine-tuned language model that performs rigorous, reasoning-driven peer review for Nature Communications manuscripts. The model generates structured reviews with an explicit chain-of-thought reasoning process before producing its final assessment.

---

## Overview

OpenReviewer is trained on real Nature Communications submissions and their corresponding peer reviews (Round 1). The model learns not just the format and style of expert reviews, but the underlying reasoning process — how to analyze a manuscript's methodology, evaluate novelty, and identify specific weaknesses with actionable suggestions.

**Key capability**: Given a full paper, the model first reasons through the manuscript in a `<think>` block, then produces a structured review covering novelty, methodology, major/minor concerns, and an overall recommendation.

---

## Training

### Approach

Supervised Fine-Tuning (SFT) on Qwen3.5-35B-A3B using QLoRA (4-bit quantization + LoRA adapters). The training data includes review-level chain-of-thought annotations — each training example contains not just the final review, but the reasoning process used to derive it.

### Data

| Split | Samples | Avg. Tokens |
|-------|---------|-------------|
| Train | 26,816 | 22,932 |
| Validation | 717 | — |
| Test | 207 | — |

Source: ~49,555 Nature Communications papers with open peer review, filtered through an 8-stage data pipeline.

### Base Model

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) — a 35B Mixture-of-Experts model with ~3B active parameters per forward pass.

### Hardware

4× NVIDIA GH200 120GB on NCSA DeltaAI (`ghx4` partition).

### Training config

See [`agents/training/configs/phase2_qlora_v3.yaml`](agents/training/configs/phase2_qlora_v3.yaml) for full hyperparameters. Key settings:

```
QLoRA rank=16, alpha=32
max_length=16384, truncation=left
3 epochs, effective batch=32
lr=5e-5, cosine scheduler, warmup=10%
Liger FusedLinearCrossEntropy (chunked, OOM-safe)
```

For complete technical details, see [TRAINING.md](TRAINING.md).

---

## Repository Structure

```
OpenReviewer/
├── agents/
│   ├── data_prep/              # Data pipeline (fetch, parse, structure papers)
│   └── training/
│       ├── configs/            # QLoRA training configs (production + debug)
│       ├── prepare_dataset_v3.py  # Parquet → MS-SWIFT JSONL conversion
│       └── evaluate.py
├── v3/
│   ├── pipeline/               # Data pipeline source (stages 7–8: CoT generation)
│   └── patches/
│       ├── sitecustomize.py    # Liger LCE eval OOM fix
│       └── gh200_allocator.cu  # GH200 unified memory allocator
├── config/
│   └── config.yaml             # Data preparation config
├── submit_phase2_v3.slurm      # Training job script
├── submit_merge.slurm          # Merge LoRA adapter into base model
├── submit_quantize.slurm       # Convert merged model → GGUF Q4_K_M
├── submit_eval.slurm           # Evaluation job script
├── Modelfile                   # Ollama deployment config
├── TRAINING.md                 # Full technical documentation
├── requirements.txt
└── setup_env.sh
```

---

## Deployment

After training, the model is converted to GGUF format for local offline use via [Ollama](https://ollama.com):

```bash
# 1. Merge LoRA adapter into base model
sbatch submit_merge.slurm

# 2. Quantize to Q4_K_M GGUF (~22 GB)
sbatch submit_quantize.slurm

# 3. Download and run locally
scp <cluster>:<path>/OpenReviewer-Q4_K_M.gguf ~/Downloads/
ollama create openreviewer -f Modelfile
ollama run openreviewer
```

**Hardware requirements for local inference:**
- Apple Silicon with ≥36 GB unified memory (M3 Pro / M4 Max recommended)
- Or any machine with ≥24 GB RAM (CPU inference)

---

## Training Status

| Metric | Value |
|--------|-------|
| Current step | ~790 / 2514 |
| Progress | ~31% (epoch 0.9 / 3) |
| Best eval loss | 1.056 (step 750) |
| Train/eval gap | < 0.03 (no overfitting) |
| Cluster job | NCSA DeltaAI `ghx4`, 4× GH200 |

---

## Engineering Notes

**Eval OOM fix**: Qwen3.5's vocabulary has 152,064 tokens. Standard cross-entropy materializes a `(seq_len × vocab_size)` logit tensor — at 16k sequence length this is ~4.7 GB per GPU. We patch `Qwen3_5MoeForCausalLM.forward` via `v3/patches/sitecustomize.py` to force chunked computation (Liger FusedLinearCrossEntropy) in both training and eval, eliminating the OOM without any loss in accuracy.

**Checkpoint resumption**: Each SLURM job runs for 48 hours. Training resumes across jobs via `--resume_from_checkpoint`. All intermediate checkpoints are independently usable models.
