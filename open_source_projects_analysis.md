# 开源审稿项目分析报告

**分析日期**: 2026-07-06  
**工作目录**: `/opt/data/workspace/projects/ai-agents/reviewer-corpus/`

---

## 1. chenggoj/OpenReviewer

### 1.1 项目概述
- **仓库**: https://github.com/chenggoj/OpenReviewer
- **定位**: 基于 Nature Communications 透明评审数据微调 LLM（Qwen3.5-35B-A3B），生成推理驱动的同行评审
- **训练方式**: SFT + QLoRA（4-bit量化 + LoRA适配器）
- **训练数据**: ~49,555 篇 Nature Comm 原始论文，经8阶段pipeline过滤后保留 26,816 训练样本 + 717 验证 + 207 测试

### 1.2 数据来源
两个互补的数据获取路径：

**路径A — Mendeley "Corpus of Transparent Peer Review" 数据集**:
- 包含 BioSciences (BS) 和 PhysicalSciences (PS) 两大类别
- 元数据PDF: `Metadata of BS.pdf` / `Metadata of PS.pdf`
- 审稿报告: `.txt` 文件 (RR = Reviewer Report, AR = Author Response)

**路径B — 直接爬虫采集**:
- Stage 0: 通过 CrossRef API 按年(2016–2026)分页获取所有 NatComms DOI
- Stage 1: 爬取 nature.com 文章页面，检测 "Peer Review File" 链接
- PRF URL 模式: `https://static-content.springer.com/esm/art%3A{encoded_doi}/MediaObjects/{journal_num}_{year}_{article_num}_MOESM1_ESM.pdf`
- Stage 2: 获取论文全文 (Semantic Scholar / PubMed Central API)
- Stage 3: 下载审稿 PDF
- Stage 4–8: 解析、结构化、CoT 生成、数据组装

### 1.3 学科分类（关键发现）

Physical Sciences 子学科前缀（`metadata_parser.py` 第55-58行）:
```python
_PS_MINOR_PREFIXES = (
    "Astronomy", "Chemistry", "Earth", "Nanotechnology",
    "Optics", "Physics",   # ← 包含光学！
)
```

**结论: OpenReviewer 的数据集中包含光学 (Optics) 领域的审稿数据。**

论文 ID 格式: `NC_PS_OPT_NNN`（物理科学-光学类）

### 1.4 训练数据格式

**JSON 结构** (MS-SWIFT JSONL):
```json
{
  "paper_id": "NC_PS_OPT_042",
  "domain": "Optics",
  "reviewer_id": 1,
  "round": 1,
  "source": "pmc_xml",
  "messages": [
    {"role": "system", "content": "You are an expert peer reviewer for Nature Communications..."},
    {"role": "user", "content": "Please provide a rigorous peer review...\n\n---\n\n[论文全文]"},
    {"role": "assistant", "content": "<think>\n推理过程...\n</think>\n\n**Summary**\n...\n\n**Major Concerns**\n...\n\n**Minor Concerns**\n..."}
  ]
}
```

**两种训练格式**:
1. `single_round.jsonl` — 单轮：论文 → 审稿意见
2. `multi_round.jsonl` — 多轮：论文 → 审稿 → 作者回复 → 二审 → ...

**V3 核心改进**: 每条训练样本包含 `<think>...</think>` 推理链（Chain-of-Thought），不只是模仿格式，而是学习推理路径。

### 1.5 数据可用性评估
| 维度 | 评估 |
|------|------|
| 光学数据是否存在 | ✅ 是，Optics 是明确分类 |
| 是否有预构建数据文件 | ❌ 否，只有代码，无预构建数据集 |
| 能否直接提取光学审稿 | ❌ 需要运行完整 pipeline（需 API 密钥、爬虫基础设施） |
| 光学样本数量 | 未知（~49,555 篇总数中 Optics 占比） |
| 数据过滤能力 | pipeline 支持按 domain 字段筛选，但代码中未实现光学单独提取 |

---

## 2. nature-rebuttal-lens (outlier27-cell/nature-rebuttal-lens)

### 2.1 项目概述
- **仓库**: https://github.com/outlier27-cell/nature-rebuttal-lens
- **定位**: Manuscript-aware 跨学科 Author Rebuttal Assistant（作者回复信辅助工具）
- **功能**: 基于 Nature 透明评审案例，帮助作者撰写 rebuttal（回复信）
- **数据源**: `scraped_data/20_curated/final_nature_science_peer_review_corpus` / `final_nature_ai_comments`

### 2.2 数据格式和工作流
- **输入**: 原始 JSON 文件，每篇包含 `{doi, title, journal, year, peer_review, ...}`
- **peer_review 结构**: `{reviewer_reports: [...], author_response, decision_letter}`
- **AI 相关性评分**: 数据包含 `ai_relevance_score` 字段

### 2.3 处理管道
1. **Normalize**: 原始 JSON → `PaperRecord`（标准化论文记录）
2. **Taxonomy**: 定义评论分类体系（10 种审稿关注类型 + 10 种回复策略 + 5 种技能标签）
3. **Annotate**: 规则引擎标注审稿意见类型（关键词匹配）
4. **Rebuttal Lens**: 多智能体 DAG 工作流，生成回复信草稿

### 2.4 审稿关注分类（Taxonomy）
| 类型 | 定义 |
|------|------|
| baseline_comparison | 基线/对比实验 |
| ablation_mechanism | 消融/机制分析 |
| reproducibility_reporting | 可复现性/数据开放 |
| statistics_significance | 统计显著性 |
| generalization_scope | 泛化/适用范围 |
| experimental_design | 实验设计 |
| dataset_bias_ethics_safety | 偏倚/伦理/安全 |
| novelty_positioning | 新颖性/定位 |
| clarity_presentation | 清晰度/表达 |
| theoretical_validity | 理论有效性 |

### 2.5 学科分析
**结论: 此项目的分类体系偏向 AI/ML 领域**，关键词如 "baseline", "ablation", "sota", "SHAP" 等主要针对机器学习论文。
- 没有明确的光学/光子学分类
- 示例数据为通用模板（AI 数据集划分相关的审稿意见）
- **不包含光学领域审稿数据**（或即使有也是少量且未被特别标注）

### 2.6 数据可用性评估
| 维度 | 评估 |
|------|------|
| 是否有预构建数据文件 | ❌ 否，只有代码框架和示例 |
| 光学数据 | ❌ 无光学专项数据 |
| 学科覆盖 | 偏向 AI/ML |
| 实际用途 | rebuttal 辅助工具，非训练数据源 |

---

## 3. songxxzp/OpenReviewers

**克隆失败**（120 秒超时），可能是仓库较大或网络问题。建议稍后重试。

---

## 4. 综合结论

### 光学/光子学审稿数据可用性

| 项目 | 包含光学数据 | 可直接获取 | 推荐做法 |
|------|:-----------:|:---------:|---------|
| **OpenReviewer** | ✅ **是** | ❌ 需运行 pipeline | 复用 pipeline 代码，筛选 Optics 领域论文 |
| **nature-rebuttal-lens** | ❌ 否 | N/A | 不适用 |
| **OpenReviewers** | ❓ 未知 | 克隆失败 | 待确认 |

### 推荐方案

**最有价值的途径**是利用 OpenReviewer 的 pipeline 代码：

1. **复用 PRF URL 模式**（与用户已知模板一致）:
   ```
   https://static-content.springer.com/esm/art%3A{encoded_doi}/MediaObjects/{journal_num}_{year}_{article_num}_MOESM1_ESM.pdf
   ```

2. **利用 CrossRef API 获取 DOI** + **标题关键词筛选**（optics, photonics, light, laser, spectroscopy, diffraction, waveguide 等）

3. **下载 PRF PDF** → 解析审稿意见 → 筛选光学相关论文

4. **或者利用用户已扫描的 138+ 篇 Nature Comm 2025 PRF**，对标题进行光学关键词筛选后直接下载审稿 PDF

### 关键代码文件参考
- DOI 发现: `openreviewer/pipeline/stages/stage0_discover.py`
- PRF 检测: `openreviewer/pipeline/stages/stage1_tpr_filter.py`
- 审稿解析: `openreviewer/pipeline/utils/review_parser.py`
- 元数据解析（含 Optics 分类）: `openreviewer/agents/data_prep/metadata_parser.py`
- 训练数据构建: `openreviewer/agents/data_prep/training_builder.py`
