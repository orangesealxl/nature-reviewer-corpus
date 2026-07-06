# Nature 透明同行评审语料库 — 扩展版 (2026-07-06)

## 语料规模

| 指标 | 数值 |
|------|------|
| 原始 PDF 数量 | 256 |
| 解析成功 | 253 (98.8%) |
| 总评论单元 | 215,642 |
| 标注评论单元 | 3,001 |
| 审稿人-作者配对 | 888 (153 含回复) |
| 新增物理/光学 DOI 候选 | 1,121 |
| 总文本量 | ~318 万词 (新解析部分) |

## 来源期刊

| 来源分类 | 评论单元数 |
|----------|-----------|
| nature-hydrology | 98,526 |
| nature-materials-science | 76,298 |
| nature-chemistry | 26,512 |
| nature-climate-ecology | 8,194 |
| nature-atmospheric-science | 6,112 |

## 标注体系（基于 Nature RebuttalLens Taxonomy）

### 审稿关注类型 (Concern Types)
- clarity_presentation: 874
- experimental_design: 339
- reproducibility_reporting: 191
- novelty_positioning: 162
- baseline_comparison: 156
- ablation_mechanism: 144
- theoretical_validity: 56
- dataset_bias_ethics_safety: 40
- generalization_scope: 27
- statistics_significance: 25

### 深层关切 (Tacit Concerns)
- methodological_maturity: 679
- novelty_positioning: 474
- presentation_as_epistemic_signal: 374
- evidence_chain_stability: 269
- community_standard_fit: 143
- scope_and_claim_boundary: 101

### 作者回复策略 (Response Strategies)
- editorial_only_change: 196
- justify_method_choice: 41
- reframe_contribution: 33
- acknowledge_and_fix: 32
- clarify_existing_evidence: 28

### 证据行动 (Evidence Actions)
- literature_repositioning: 293
- figure_table_revision: 143
- code_data_availability: 141
- method_clarification: 63

## 产出文件

| 文件 | 描述 |
|------|------|
| `all_review_units_index.csv` | 215K 评论单元，含来源、DOI、类型、文本 |
| `labeled_review_corpus.jsonl` | 3,001 条标注记录，含 concern_type, tacit_concern, response_strategy, evidence_action |
| `paired_reviewer_author_corpus.jsonl` | 888 组审稿人-作者配对 |
| `labeled_reviewer_corpus.jsonl` | 2,014 条标注审稿意见 |
| `labeled_response_corpus.jsonl` | 4,038 条标注作者回复 |
| `nature-physics-optics_comm_source_index.csv` | 1,121 个 Nature Communications 物理/光学 DOI 候选 |
| `parsed_reviews/*.json` | 254 个解析后的 JSON 文件 |

## 下一步

1. 对 1,121 个新 DOI 进行 PRF URL 验证和下载（需要批量 curl HEAD）
2. 使用 LLM 对标注结果进行抽样校验和修正
3. 构建训练数据集（fine-tuning format）
