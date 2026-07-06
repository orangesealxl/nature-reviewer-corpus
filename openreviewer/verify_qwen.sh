#!/bin/bash
#SBATCH --job-name=qwen_verify
#SBATCH --account=bgjc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/bgjc/cjiang1/OpenReviewer/qwen_verify_%j.log
#SBATCH --error=/projects/bgjc/cjiang1/OpenReviewer/qwen_verify_%j.log

set -e

PROJECT=/projects/bgjc/cjiang1/OpenReviewer
MODEL_DIR=${PROJECT}/models/Qwen3.5-35B-A3B
HF_HOME=${PROJECT}/hf_cache
HF_TOKEN=${HF_TOKEN}  # Set via environment variable — do NOT hardcode tokens
CONDA=/u/cjiang1/miniforge3

echo "=== 节点信息 ==="
hostname && date
nvidia-smi | head -15

echo ""
echo "=== 激活 openreviewer 环境 ==="
source ${CONDA}/etc/profile.d/conda.sh
conda activate openreviewer

export HF_HOME=${HF_HOME}
export HF_TOKEN=${HF_TOKEN}

echo ""
echo "=== 检查模型文件 ==="
SAFETENSORS_COUNT=$(ls ${MODEL_DIR}/*.safetensors 2>/dev/null | wc -l)
echo "当前 safetensors 文件数: ${SAFETENSORS_COUNT} / 预期 ~24"

if [ "${SAFETENSORS_COUNT}" -lt 5 ]; then
    echo ""
    echo "=== 下载 Qwen3.5-35B-A3B 到 ${MODEL_DIR} ==="
    huggingface-cli download Qwen/Qwen3.5-35B-A3B \
        --local-dir ${MODEL_DIR} \
        --resume-download \
        --token ${HF_TOKEN}
    echo "下载完成，退出码: $?"
else
    echo "模型文件已存在，跳过下载"
fi

echo ""
echo "=== 模型文件统计 ==="
ls ${MODEL_DIR}/*.safetensors 2>/dev/null | wc -l
du -sh ${MODEL_DIR}

echo ""
echo "=== GPU + PyTorch 验证 ==="
python - << 'PY'
import torch
print(f"torch: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
print(f"GPU 数量: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}  显存: {p.total_memory/1024**3:.1f} GB")
PY

echo ""
echo "=== 加载 Qwen3.5-35B-A3B 并推理测试 ==="
python - << 'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/projects/bgjc/cjiang1/OpenReviewer/models/Qwen3.5-35B-A3B"

print("加载 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
print(f"  vocab size: {tokenizer.vocab_size}")

print("加载模型 (bfloat16, device_map=auto)...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
total_params = sum(p.numel() for p in model.parameters()) / 1e9
print(f"  参数量: {total_params:.2f}B")
print(f"  设备分布: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'auto'}")

print("\n推理测试...")
messages = [{"role": "user", "content": "What is 1+1? Answer briefly."}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)
response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"  模型回复: {response}")

print("\n=== 全部验证通过 ===")
PY

echo ""
echo "=== 作业完成 ===" && date
