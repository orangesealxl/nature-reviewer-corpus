# Data Format Documentation

## Overview

This document describes the data formats used across the Nature Reviewer Corpus. All data files are organized under `data/` by processing stage.

## Directory Layout

```
data/
├── raw/                   # 原始数据（PDF + 解析 JSON）
│   ├── prf_pdfs/          # 244 个原始 PRF PDF (1,019 MB)
│   ├── parsed/            # 254 个解析后的 JSON (22 MB)
│   ├── all_prf_entries.json
│   └── validated_labels_sample.json
├── processed/             # 标注语料（7 个文件, 64 MB）
├── datasets/              # 训练数据集（19 个文件, 606 MB）
│   └── archive/           # 旧版本数据集（16 个文件）
└── indices/               # CSV 索引文件（23 个文件, 85 MB）
```

## Raw Data

### Peer Review PDFs (`data/raw/prf_pdfs/`)

Original transparent peer review PDF files from Nature Portfolio journals. Each PDF contains:
1. **Reviewer Comments** - Independent evaluations from 2-3 reviewers
2. **Editor Decision** - Preliminary and final editorial decisions
3. **Author Responses** - Point-by-point replies to reviewer comments
4. **Revision Annotations** - Marked changes in the manuscript

File naming convention: `{subject}_{doi}_{title}_peer_review.pdf`

### Parsed Reviews (`data/raw/parsed/`)

JSON files extracted from PDFs using PyMuPDF (fitz). Each file contains:

```json
{
  "doi": "10.1038/s41467-024-45001-y",
  "title": "...",
  "journal": "Nature Communications",
  "segments": [
    {
      "speaker": "reviewer_1",
      "section": "major",
      "text": "...",
      "page": 3
    },
    {
      "speaker": "author",
      "section": "response_to_reviewer_1",
      "text": "...",
      "page": 8
    }
  ]
}
```

Speaker types: `reviewer_1`, `reviewer_2`, `reviewer_3`, `editor`, `author`
Section types: `major`, `minor`, `general_comments`, `response_to_*`

## Structured Data

### Review Units Index (`data/indices/all_review_units_index.csv`)

215,642 review units in CSV format with columns:

| Column | Description | Example |
|--------|-------------|---------|
| `source_pdf` | Source PDF filename | `atmospheric_10.1038...pdf` |
| `doi` | Paper DOI | `10.1038/s41467-024-45001-y` |
| `title` | Paper title | `...` |
| `segment_type` | Segment category | `reviewer_comment` |
| `reviewer_id` | Reviewer identifier | `reviewer_1` |
| `round` | Review round | `1` |
| `paragraph_index` | Paragraph position | `3` |
| `text` | Full text of the comment | `"The experimental design..."` |
| `word_count` | Word count | 45 |

Per-domain indices are also available: `data/indices/nature-{domain}_*_index.csv`

### Labeled Corpus (`data/processed/labeled_reviewer_corpus_expanded.jsonl`)

2,492 labeled reviewer segments in JSONL format:

```json
{
  "doi": "10.1038/s41467-024-45001-y",
  "speaker": "reviewer_1",
  "text": "The experimental design lacks...",
  "labels": {
    "concern_type": "experimental_design",
    "tacit_concern": "methodological_maturity",
    "severity": "high"
  },
  "metadata": {
    "journal": "Nature Communications",
    "subject": "atmospheric-science",
    "word_count": 156
  }
}
```

### Paired Corpus (`data/processed/paired_reviewer_author_corpus.jsonl`)

888 reviewer-author response pairs:

```json
{
  "doi": "10.1038/s41467-024-45001-y",
  "reviewer_comment": {
    "reviewer": "reviewer_1",
    "text": "..."
  },
  "author_response": {
    "text": "...",
    "response_strategy": "acknowledge_and_fix",
    "evidence_action": "method_clarification"
  }
}
```

## Training Datasets

### Combined Chat Format v4 (`data/datasets/ds_combined_chat_v4_full.jsonl`)

28,238 samples in ChatML format (latest version). Pre-split:
- `ds_combined_chat_v4_train.jsonl` — 22,590 samples (80%)
- `ds_combined_chat_v4_val.jsonl` — 2,824 samples (10%)
- `ds_combined_chat_v4_test.jsonl` — 2,824 samples (10%)

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an expert in scientific peer review analysis..."
    },
    {
      "role": "user",
      "content": "Classify the concern type..."
    },
    {
      "role": "assistant",
      "content": "experimental_design"
    }
  ],
  "task_type": "concern_classification"
}
```

Task types distribution:

| Task Type | Samples | Description |
|-----------|---------|-------------|
| `concern_classification` | 7,476 | 审稿关注类型分类 |
| `tacit_concern_classification` | 7,476 | 隐性关切分类 |
| `multi_label_classification` | 4,984 | 多标签联合分类 |
| `comment_analysis` | 4,984 | 评论综合分析 |
| `response_strategy_prediction` | 1,106 | 回复策略预测 |
| `evidence_action_prediction` | 1,106 | 证据动作预测 |
| `chain_of_thought` | 553 | 链式推理分析 |
| `full_prediction` | 553 | 全维度预测 |

### Concern Classification (`data/datasets/ds_concern_classification_expanded.jsonl`)

2,492 samples for concern type classification (expanded version):

```json
{
  "instruction": "Classify the type of concern raised in this reviewer comment.",
  "input": "The experimental design lacks...",
  "output": "experimental_design",
  "metadata": {
    "doi": "10.1038/s41467-024-45001-y",
    "task_type": "concern_classification"
  }
}
```

### Multi-Label Classification (`data/datasets/ds_multi_label_classification_expanded.jsonl`)

2,492 samples with multiple labels per sample:

```json
{
  "instruction": "Analyze this reviewer comment for all applicable concern types and tacit concerns.",
  "input": "The authors claim...",
  "output": {
    "concern_type": "novelty_positioning",
    "tacit_concern": "novelty_positioning",
    "severity": "medium"
  }
}
```

### Comment Analysis (`data/datasets/ds_comment_analysis_expanded.jsonl`)

2,492 samples for comprehensive comment analysis:

```json
{
  "instruction": "Analyze this reviewer comment for concern type, severity, and tacit concerns.",
  "input": "The authors claim...",
  "output": {
    "concern_type": "novelty_positioning",
    "severity": "medium",
    "tacit_concern": "novelty_positioning",
    "key_points": ["...", "..."]
  }
}
```

### Response Strategy Prediction (`data/datasets/ds_response_prediction.jsonl`)

1,766 samples for response strategy classification:

```json
{
  "instruction": "Identify the response strategy used by the author.",
  "input": "We thank the reviewer...",
  "output": "acknowledge_and_fix"
}
```

### Rebuttal Generation (`data/datasets/ds_rebuttal_generation_v3.jsonl`)

1,766 samples for rebuttal generation:

```json
{
  "instruction": "Generate a rebuttal response to this reviewer comment.",
  "input": {
    "reviewer_comment": "...",
    "manuscript_excerpt": "..."
  },
  "output": "We appreciate this insightful comment..."
}
```

## Augmented Datasets

### Instruction Variants (`data/datasets/ds_augmented_instruction_variants.jsonl`)

13,554 samples with alternative instruction phrasings:

```json
{
  "original_instruction": "Classify the concern type.",
  "variant_instruction": "What category of reviewer feedback does this represent?",
  "input": "...",
  "output": "experimental_design",
  "variant_id": 1
}
```

### Few-Shot Templates (`data/datasets/ds_augmented_fewshot.jsonl`)

1,834 samples with few-shot context:

```json
{
  "few_shot_examples": [
    {"input": "...", "output": "..."},
    {"input": "...", "output": "..."},
    {"input": "...", "output": "..."}
  ],
  "test_input": "...",
  "test_output": "..."
}
```

### New Task Types (`data/datasets/ds_augmented_new_tasks.jsonl`)

1,198 samples for 3 new task types:

1. **review_quality_assessment** - Rate review quality (high/medium/low)
2. **reviewer_tone_analysis** - Classify tone (constructive/critical/dismissive)
3. **concern_priority_ranking** - Rank concerns by severity

```json
{
  "task_type": "review_quality_assessment",
  "input": "...",
  "output": {
    "quality": "high",
    "reasoning": "Detailed, specific, well-structured feedback..."
  }
}
```

### Multi-Turn Dialog (`data/datasets/ds_augmented_multiturn.jsonl`)

6,761 samples with multi-turn conversations:

```json
{
  "messages": [
    {"role": "user", "content": "Analyze this reviewer comment..."},
    {"role": "assistant", "content": "The comment raises..."},
    {"role": "user", "content": "What response strategy would you recommend?"},
    {"role": "assistant", "content": "I recommend acknowledge_and_fix..."}
  ]
}
```

### Combined Augmented (`data/datasets/ds_augmented_combined.jsonl`)

23,347 shuffled samples combining all augmented types.

## Taxonomy Definitions

See `taxonomy/` directory for JSON Schema definitions of all label types.

| File | Description |
|------|-------------|
| `concern_taxonomy.v1.json` | 10 concern types with descriptions |
| `tacit_concern_taxonomy.v1.json` | 10 tacit concern types |
| `response_strategy_taxonomy.v1.json` | 10 response strategies |
| `evidence_action_taxonomy.v1.json` | 14 evidence actions |
| `author_positioning_taxonomy.v1.json` | Author positioning types |
| `editor_signal_taxonomy.v1.json` | Editor signal types |
| `skill_taxonomy.v1.json` | Required skill types |
| `tone_commitment_taxonomy.v1.json` | Tone and commitment levels |
| `institutional_signal_taxonomy.v1.json` | Institutional signals |
