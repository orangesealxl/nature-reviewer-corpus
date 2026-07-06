# nature-reviewer-corpus

**Nature 系列期刊透明同行评审语料库 — 结构化评论单元、四维标注体系与训练数据集**

> 从 Nature Portfolio 的 Transparent Peer Review (TPR) 功能中采集的真实审稿意见、作者回复和编辑决定，经 PDF 解析、结构化提取和规则标注后形成的多维研究语料库。

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-blue.svg)](LICENSE)
[![Data Version](https://img.shields.io/badge/version-v1.0-green.svg)](data/)
[![Dataset Size](https://img.shields.io/badge/samples-28,238-orange.svg)](data/datasets/)

## 📊 数据规模

| 指标 | 数值 |
|------|------|
| 原始 PRF PDF 数量 | 244（1,019 MB） |
| 解析成功 | 254 个结构化 JSON |
| 全量评论单元（行级） | 215,642（69 MB） |
| 审稿人评论段落 | 2,492 |
| 作者回复段落 | 484 |
| 审稿-回复配对（松耦合） | 1,766 组 |
| 四维完整标注配对 | 553 组 |
| 训练样本（指令格式） | 28,238 条 |
| 训练样本（对话格式） | 28,238 条 |
| 总文本量 | ~318 万词 |
| 唯一 DOI | 211 |
| 覆盖期刊 | 10 种 Nature 系列期刊 |

## 📚 来源期刊分布

| 期刊 | 数量 | 主要领域 |
|------|------|----------|
| Nature Communications | 159 | 多学科（材料、化学、大气、水文等） |
| Nature | 60 | 各学科旗舰 |
| Humanities and Social Sciences Communications | 8 | 人文社科 |
| Communications Engineering | 4 | 工程 |
| Nature Chemistry | 4 | 化学 |
| Nature Reviews Neuroscience | 2 | 神经科学 |
| Nature Computational Science | 2 | 计算科学 |
| Nature Sustainability | 2 | 可持续性 |
| Nature Climate Change | 2 | 气候变化 |
| Nature Geoscience | 1 | 地球科学 |

## 🏷️ 技能领域分布

| 领域 | PDF 数 | 评论单元数 |
|------|--------|-----------|
| materials-science | 83 | 76,298 |
| hydrology | 80 | 98,526 |
| chemistry | 40 | 26,512 |
| atmospheric-science | 35 | 6,112 |
| climate-ecology | 6 | 8,194 |

## 📁 目录结构

```
nature-reviewer-corpus/
├── README.md                      # 本文件
├── LICENSE                        # CC BY-NC-SA 4.0
├── CITATION.bib                   # 引用格式
├── DATA.md                        # 数据格式详细说明
├── QUICKSTART.md                  # 快速上手指南
│
├── data/                          # 数据文件（按处理阶段组织）
│   ├── raw/                       # 原始数据
│   │   ├── prf_pdfs/              # 244 个原始 PRF PDF (1,019 MB)
│   │   ├── parsed/                # 254 个解析后的 JSON (22 MB)
│   │   ├── all_prf_entries.json   # PRF 条目索引
│   │   └── validated_labels_sample.json
│   ├── processed/                 # 标注语料（7 个文件, 64 MB）
│   │   ├── labeled_reviewer_corpus_expanded.jsonl  # 2,492 条审稿标注
│   │   ├── labeled_author_corpus_expanded.jsonl     # 484 条作者回复标注
│   │   ├── ds_reviewer_response_pairs.jsonl         # 1,766 组配对
│   │   ├── ds_comprehensive_labeled.jsonl           # 553 组四维完整标注
│   │   └── ...
│   ├── datasets/                  # 训练数据集（19 个文件, 606 MB）
│   │   ├── ds_instruction_format_v3.jsonl           # 28,238 指令格式
│   │   ├── ds_combined_chat_v4_full.jsonl           # 28,238 对话格式
│   │   ├── ds_combined_chat_v4_train.jsonl          # 22,590 训练集 (80%)
│   │   ├── ds_combined_chat_v4_val.jsonl            # 2,824 验证集 (10%)
│   │   ├── ds_combined_chat_v4_test.jsonl           # 2,824 测试集 (10%)
│   │   ├── ds_concern_classification_expanded.jsonl # 2,492 关注分类
│   │   ├── ds_multi_label_classification_expanded.jsonl  # 2,492 多标签
│   │   ├── ds_comment_analysis_expanded.jsonl       # 2,492 评论分析
│   │   ├── ds_response_prediction.jsonl             # 1,766 回复预测
│   │   ├── ds_rebuttal_generation_v3.jsonl          # 1,766 反驳生成
│   │   ├── ds_augmented_*.jsonl                     # 数据增强集
│   │   └── archive/                                 # 旧版本数据集 (16 个文件)
│   └── indices/                   # CSV 索引文件（23 个文件, 85 MB）
│       ├── all_review_units_index.csv               # 215,642 行全量索引
│       └── nature-{domain}_*.csv                    # 按领域分类的索引
│
├── taxonomy/                      # 标注体系定义（10 个 JSON Schema 文件）
│   ├── concern_taxonomy.v1.json          # 审稿关注类型 (10 类)
│   ├── tacit_concern_taxonomy.v1.json    # 隐性关切 (10 类)
│   ├── response_strategy_taxonomy.v1.json # 回复策略 (10 类)
│   ├── evidence_action_taxonomy.v1.json  # 证据动作 (14 类)
│   └── ...
│
├── scripts/                       # 处理脚本（9 个）
│   ├── discover_prf.py                    # PRF 发现与验证
│   ├── expand_nature_prf_pipeline.py      # PDF 解析流水线
│   ├── augment_corpus.py                  # 数据增强
│   ├── validate_labels.py                 # 标注验证
│   └── ...
│
├── paper/                         # 论文与文档
│   └── nature_reviewer_corpus_v1.md      # 数据集论文
│
├── nature-rebuttal-lens/          # 相关项目: 多智能体 rebuttal 分析系统
├── openreviewer/                  # 相关项目: 审稿模型微调代码
└── figpad/                        # 相关项目: Nature 风格学术写作润色 Skill
```

## 🏷️ 标注体系（基于 Nature RebuttalLens Taxonomy）

四维标注框架：`concern_type` + `tacit_concern`（审稿侧）→ `response_strategy` + `evidence_action`（回复侧）

### 审稿关注类型 (Concern Types) — 10 类

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| `reproducibility_reporting` | 732 | 29.4% | 要求更清晰的数据、代码、参数、协议或可用性信息 |
| `clarity_presentation` | 671 | 26.9% | 要求更清晰的措辞、图表、图注、组织结构 |
| `experimental_design` | 511 | 20.5% | 质疑实验、对照、验证或研究设计 |
| `ablation_mechanism` | 406 | 16.3% | 要求消融实验、机制分析或方法原理解释 |
| `novelty_positioning` | 82 | 3.3% | 质疑原创性、贡献或与相关工作的定位 |
| `baseline_comparison` | 41 | 1.6% | 质疑是否与前人方法进行了适当比较 |
| `generalization_scope` | 24 | 1.0% | 质疑论断是否在报告设置之外成立 |
| `theoretical_validity` | 13 | 0.5% | 质疑假设、形式有效性或理论合理性 |
| `statistics_significance` | 12 | 0.5% | 质疑统计检验、不确定性或显著性 |
| `dataset_bias_ethics_safety` | 4 | 0.2% | 提出偏差、公平性、伦理或安全问题 |

### 隐性关切 (Tacit Concerns) — 10 类

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| `methodological_maturity` | 1,158 | 46.5% | 质疑方法是否足够成熟、稳健或有据可依 |
| `community_standard_fit` | 810 | 32.5% | 引用预期基线、基准、报告规范或领域标准 |
| `novelty_positioning` | 192 | 7.7% | 质疑贡献是否真正新颖或定位是否恰当 |
| `presentation_as_epistemic_signal` | 177 | 7.1% | 将呈现清晰度视为证据可靠性的信号 |
| `evidence_chain_stability` | 125 | 5.0% | 质疑图表、统计、方法和论断是否形成稳定证据链 |
| `scope_and_claim_boundary` | 30 | 1.2% | 质疑论断是否超越证据或上下文范围 |

### 作者回复策略 (Response Strategies) — 10 类

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| `acknowledge_and_fix` | 380 | 68.7% | 接受意见并报告具体修改 |
| `editorial_only_change` | 90 | 16.3% | 以编辑/格式化/图注更新作答 |
| `clarify_existing_evidence` | 32 | 5.8% | 解释已有证据，未做新工作 |
| `justify_method_choice` | 23 | 4.2% | 为设计/数据集/指标/模型选择辩护 |
| `reframe_contribution` | 22 | 4.0% | 改变贡献框架或强调不同价值主张 |
| `contest_reviewer_premise` | 6 | 1.1% | 礼貌地不同意审稿人前提 |

### 证据动作 (Evidence Actions) — 14 类

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| `figure_table_revision` | 249 | 45.0% | 修改图表、图注或视觉呈现 |
| `code_data_availability` | 145 | 26.2% | 提供代码、数据、权重、协议或可用性详情 |
| `no_new_evidence_explanation_only` | 78 | 14.1% | 仅解释现有证据，未做新工作 |
| `supplementary_material_revision` | 41 | 7.4% | 将证据移至或添加至补充材料 |
| `method_clarification` | 22 | 4.0% | 澄清方法、假设或实现 |
| `new_analysis` | 10 | 1.8% | 报告新分析、基准、稳健性检查 |
| `claim_narrowing` | 4 | 0.7% | 缩小论断或减少过度声明 |
| `literature_repositioning` | 4 | 0.7% | 更新相关工作或贡献定位 |

## 🚀 快速使用

```python
import json

# 1. 加载训练集（对话格式）
with open("data/datasets/ds_combined_chat_v4_train.jsonl") as f:
    train_data = [json.loads(line) for line in f]

print(f"Training samples: {len(train_data)}")

# 2. 查看样本结构
sample = train_data[0]
print(sample["messages"][:2])  # 前两轮对话
print(f"Task type: {sample['task_type']}")

# 3. 加载标注语料（审稿人侧）
with open("data/processed/labeled_reviewer_corpus_expanded.jsonl") as f:
    reviewer_corpus = [json.loads(line) for line in f]

# 4. 统计任务类型分布
from collections import Counter
task_types = Counter(s["task_type"] for s in train_data)
print(task_types)
# Output: Counter({
#   'concern_classification': 7476,
#   'tacit_concern_classification': 7476,
#   'multi_label_classification': 4984,
#   'comment_analysis': 4984,
#   'response_strategy_prediction': 1106,
#   'evidence_action_prediction': 1106,
#   'chain_of_thought': 553,
#   'full_prediction': 553
# })
```

更多使用示例请参见 [QUICKSTART.md](QUICKSTART.md) 和 [DATA.md](DATA.md)。

## 📖 引用

```bibtex
@misc{nature-reviewer-corpus-2026,
  title={{Nature Reviewer Corpus}: A Structured Dataset of Transparent Peer Review from Nature Portfolio},
  author={{Nature Reviewer Corpus Team}},
  year={2026},
  url={https://github.com/...},
  note={License: CC BY-NC-SA 4.0}
}
```

完整引用格式请参见 [CITATION.bib](CITATION.bib)。

## 📄 许可

- **数据**: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0](LICENSE)
- **代码**: [MIT License](nature-rebuttal-lens/LICENSE)（见子仓库）

## 🔗 相关项目

| 项目 | 描述 |
|------|------|
| [nature-rebuttal-lens](nature-rebuttal-lens/) | 多智能体 rebuttal 分析系统 |
| [openreviewer](openreviewer/) | 基于 OpenReview 语料的审稿模型微调 |
| [figpad](figpad/) | Nature 风格学术写作润色 Skill |
