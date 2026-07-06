# OpenReviewer V3 — 训练技术文档

> 本文档描述 OpenReviewer V3 模型的完整训练流程、技术细节及工程决策。

---

## 目标

训练一个真正会**推理**的 Nature Communications peer reviewer 模型。模型不仅输出评审意见，还能在 `<think>` 块中展现"从论文推导出评审意见"的完整推理过程。

---

## 训练方式：监督微调（SFT）

当前训练采用 **Supervised Fine-Tuning**，而非强化学习。

```
输入: [论文全文]
目标: <think>推理过程...</think>
      [正式评审意见]

损失函数: Cross-Entropy Loss（token 级别）
```

模型通过最大似然学习"复现"训练集中的评审风格和推理路径。V3 的核心创新在于训练数据包含了由 Qwen3.5 生成的 **review-level CoT**，使模型不只是模仿格式，而是学习推理路径。

---

## 数据集

| 分割 | 样本数 | 文件大小 | 平均 token 数 |
|------|--------|---------|--------------|
| Train | 26,816 | 1,210.5 MB | 22,932 |
| Validation | 717 | 32.6 MB | — |
| Test | 207 | 10.1 MB | — |

- **来源**：Nature Communications 论文全文 + 真实 peer review（Round 1），约 49,555 篇原始数据，经 8 个 pipeline stage 过滤后保留。
- **跳过**：11,518 篇（token 超过 32,000）
- **格式**：MS-SWIFT JSONL（每行一个 `{"messages": [...]}` 对象）
- **转换脚本**：`agents/training/prepare_dataset_v3.py`

### 数据结构

每条训练样本包含三轮对话：

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert peer reviewer for Nature Communications..."},
    {"role": "user",   "content": "<论文全文>"},
    {"role": "assistant", "content": "<think>\n推理过程...\n</think>\n\n评审意见..."}
  ]
}
```

---

## 基座模型

| 属性 | 值 |
|------|---|
| 模型 | Qwen3.5-35B-A3B |
| 架构 | MoE（Mixture of Experts） |
| 参数量 | 35B 总参数，激活约 3B |
| 词表大小 | 152,064 tokens（Qwen3.5 tokenizer） |
| 路径 | `/projects/bgjc/cjiang1/OpenReviewer/models/Qwen3.5-35B-A3B` |

MoE 架构的特点：推理时只激活部分专家网络（约 3B），实际计算量远小于全量 35B 模型，同时保留了大模型的知识容量。

---

## 训练策略：QLoRA

### 为什么用 QLoRA 而不是全量微调

- Qwen3.5-35B-A3B 全量微调需要 ~280GB 显存，4× GH200（每卡 95GB）无法承载
- QLoRA = 4-bit 量化基座（冻结）+ 低秩适配器（可训练），将显存压缩到可行范围

### QLoRA 配置

| 参数 | 值 | 说明 |
|------|---|------|
| `quant_bits` | 4 | NF4 格式量化基座模型 |
| `bnb_4bit_compute_dtype` | bfloat16 | 计算时反量化到 bf16 |
| `bnb_4bit_quant_type` | nf4 | Normal Float 4，比 fp4 精度更高 |
| `bnb_4bit_use_double_quant` | true | 二次量化，进一步压缩量化常数 |

### LoRA Adapter 配置

| 参数 | 值 | 说明 |
|------|---|------|
| `lora_rank` | 16 | 低秩矩阵的秩（越大可训练参数越多） |
| `lora_alpha` | 32 | 缩放因子，等效学习率 = lr × alpha/rank |
| `lora_dropout` | 0.05 | 防止 adapter 过拟合 |

### LoRA 注入层

```
q_proj, k_proj, v_proj, o_proj   ← 注意力层（全部）
gate_proj, up_proj, down_proj    ← MLP 投影层
```

**注意**：MoE 路由层（`gate`）未注入 LoRA，保持路由逻辑冻结，避免破坏专家分配机制。

---

## 训练超参数

| 参数 | 值 |
|------|---|
| `num_train_epochs` | 3 |
| `per_device_train_batch_size` | 1 |
| `gradient_accumulation_steps` | 8 |
| **有效批大小** | **4 GPU × 1 × 8 = 32** |
| `learning_rate` | 5e-5 |
| `lr_scheduler_type` | cosine |
| `warmup_ratio` | 0.1（前 10% steps 线性升温） |
| `weight_decay` | 0.01 |
| `max_grad_norm` | 1.0（梯度裁剪） |
| `max_length` | 16,384 tokens |
| `truncation_strategy` | left（保留 CoT + 评审，截断论文开头） |

### 训练规模

- 总步数：2,514 steps（3 epochs × 26,816 samples ÷ 32 有效批大小）
- 每步耗时：~330 秒
- 总训练时间估计：~9.7 天

---

## 硬件与集群

| 属性 | 值 |
|------|---|
| 集群 | NCSA DeltaAI |
| 节点 | 1 × GH200 节点（aarch64） |
| GPU | 4× NVIDIA GH200 120GB（每卡可用 ~95GB HBM） |
| CPU | 64 cores |
| 调度系统 | SLURM，partition: `ghx4` |
| 时间限制 | 48小时/job（需多次续训） |

### GH200 特性

GH200 是 Grace Hopper 超级芯片，GPU（Hopper）与 CPU（Grace ARM）通过 **NVLink-C2C** 互联，带宽约 900 GB/s。CPU 侧有 480 GB LPDDR5X 内存。

---

## 注意力与内核优化

| 配置 | 值 | 说明 |
|------|---|------|
| `attn_impl` | sdpa | PyTorch Scaled Dot-Product Attention，自动分发到 FlashAttention |
| `use_liger_kernel` | true | Liger Kernel 替换标准 cross-entropy 实现 |
| `bf16` | true | bfloat16 混合精度训练 |
| `gradient_checkpointing` | true | 重算激活值换显存，`use_reentrant=false` |
| `dataloader_pin_memory` | false | GH200 统一内存架构下 pin memory 无收益 |

---

## 工程关键：Eval OOM 修复

### 问题根因

Qwen3.5-35B-A3B 词表有 152,064 个 token。标准 cross-entropy 实现需要先生成完整 logit 张量：

```
seq_len × vocab_size × 2 bytes
= 16,384 × 152,064 × 2
≈ 4.7 GB（每 GPU，每 sequence）
```

训练时因 Liger Kernel 的 `skip_logits` 机制可避免此问题，但 **eval 时** `self.training=False`，导致 `skip_logits` 默认为 `False`，全量 logit 张量被实例化 → OOM。

### 修复方案

`v3/patches/sitecustomize.py` 中的 `_lce_forward_always_chunked` wrapper：

```python
def _lce_forward_always_chunked(self, *args, **kwargs):
    if kwargs.get("skip_logits") is None:
        labels = kwargs.get("labels")
        if labels is not None:
            kwargs["skip_logits"] = True  # 强制 eval 也走 chunked 路径
    return _lce_forward(self, *args, **kwargs)

Qwen3_5MoeForCausalLM.forward = _lce_forward_always_chunked
```

通过 `PYTHONPATH="$PROJ/v3/patches:..."` 注入所有 torchrun worker，在模型加载前生效。

### 环境变量配置

```bash
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:512"
export PYTHONPATH="$PROJ/v3/patches:${PYTHONPATH:-}"
export GH200_UMA_DISABLED=1   # cudaMallocManaged ~10x 慢，LCE patch 已足够防 OOM
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}
export NCCL_NET_PLUGIN=none   # 单节点 NVLink，无需网络插件
```

---

## 训练框架

| 组件 | 版本/工具 |
|------|---------|
| 训练框架 | MS-SWIFT 3.x（`swift sft`） |
| 并行策略 | DDP（DistributedDataParallel），4 进程，`torchrun` |
| 量化库 | BitsAndBytes（QLoRA 4-bit） |
| 内核优化 | Liger Kernel（FusedLinearCrossEntropy） |
| PyTorch | 2.10.0+cu129 |

---

## 评估与 Checkpoint 策略

| 配置 | 值 |
|------|---|
| `eval_steps` | 50（每 50 steps 评估一次验证集） |
| `save_steps` | 50（同步保存 checkpoint） |
| `save_total_limit` | 3（只保留最近 3 个 checkpoint） |
| `load_best_model_at_end` | true |
| `metric_for_best_model` | `eval_loss` |

### 训练曲线（截至 2026-04-09）

| Step | Epoch | Train Loss | Eval Loss |
|------|-------|-----------|-----------|
| 50   | 0.060 | ~1.17     | 1.160     |
| 100  | 0.119 | ~1.15     | 1.119     |
| 200  | 0.239 | ~1.09     | 1.080     |
| 300  | 0.358 | ~1.10     | 1.068     |
| 400  | 0.477 | ~1.07     | 1.063     |
| 500  | 0.597 | ~1.08     | 1.060     |
| 600  | 0.716 | ~1.07     | 1.058     |
| 700  | 0.835 | ~1.06     | 1.056     |
| 750  | 0.895 | ~1.07     | **1.056** |

Train loss ≈ Eval loss，差值 < 0.03，**无过拟合**。

---

## 续训机制

每次 SLURM job（48h 限制）结束后，通过 `--resume_from_checkpoint` 续训：

```bash
# 自动检测最新 checkpoint
RESUME=latest sbatch submit_phase2_v3.slurm

# 或指定路径
RESUME=/projects/bgjc/cjiang1/OpenReviewer/v3/checkpoints/phase2/v4-20260408-063058/checkpoint-750 \
  sbatch submit_phase2_v3.slurm
```

---

## 部署流程

训练完成后依次执行三步：

```
1. 训练产物：LoRA adapter（~几百 MB）
      ↓ submit_merge.slurm
2. 合并：base model + adapter → 完整 bf16 模型（~67 GB）
      ↓ submit_quantize.slurm（llama.cpp convert_hf_to_gguf.py + llama-quantize）
3. 量化：bf16 → GGUF Q4_K_M（~22 GB）
      ↓ scp 到本地
4. 本地运行：ollama create openreviewer-v3 -f Modelfile
```

### Modelfile（Ollama）

```
FROM ~/Downloads/OpenReviewer-Q4_K_M.gguf

TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}
{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
<think>

</think>

"""

PARAMETER temperature    0.7
PARAMETER top_p          0.9
PARAMETER top_k          20
PARAMETER repeat_penalty 1.15
PARAMETER num_ctx        8192
```

`<think>\n\n</think>` 前缀对应 MS-SWIFT 训练时的 `add_non_thinking_prefix=true`，告知模型跳过 thinking 阶段，直接生成评审意见。

---

## 关键路径

```
/projects/bgjc/cjiang1/OpenReviewer/
├── models/Qwen3.5-35B-A3B/                   # 基座模型
├── v3/
│   ├── data/
│   │   ├── dataset/                           # Stage 8 Parquet 数据集
│   │   └── training/swift/                    # MS-SWIFT JSONL（train/val）
│   ├── checkpoints/phase2/                    # LoRA checkpoints
│   ├── logs/                                  # SLURM 日志
│   └── patches/sitecustomize.py               # LCE eval OOM 修复
├── agents/training/
│   ├── configs/phase2_qlora_v3.yaml           # 训练超参数配置
│   └── prepare_dataset_v3.py                  # Parquet → JSONL 转换
├── submit_phase2_v3.slurm                     # 训练 job 脚本
├── submit_merge.slurm                         # LoRA merge 脚本
├── submit_quantize.slurm                      # GGUF 量化脚本
└── Modelfile                                  # Ollama 部署配置
```

---

## V3 vs V2 核心差异

| 维度 | V2 | V3 |
|------|----|----|
| 训练数据 CoT | Summary-level（整篇评审的总结推理） | Review-level（每条意见的推理过程） |
| 模型能力 | 模仿格式 | 学习推理路径 |
| `enable_thinking` | false | true |
| `max_length` | 受 H100 80GB 限制 | 16,384（GH200 120GB） |
| 验证集 | 空 | 717 样本 |
| 过拟合监控 | 无 | eval_loss 每 50 steps 记录 |
