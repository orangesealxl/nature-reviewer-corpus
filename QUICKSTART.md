# Quick Start Guide

## Prerequisites

```bash
# Python 3.8+
pip install jsonlines pandas matplotlib seaborn
```

## Loading Datasets

### 1. Load the Labeled Corpus

```python
import json

# Load labeled reviewer corpus (expanded version)
with open("data/processed/labeled_reviewer_corpus_expanded.jsonl") as f:
    corpus = [json.loads(line) for line in f]

print(f"Total labeled segments: {len(corpus)}")
# Total labeled segments: 2492

# Explore a sample
sample = corpus[0]
print(json.dumps(sample, indent=2))
```

### 2. Load Training Datasets (Latest — v4)

```python
import json

# Combined chat format v4 (ready for SFT)
with open("data/datasets/ds_combined_chat_v4_train.jsonl") as f:
    train_data = [json.loads(line) for line in f]

with open("data/datasets/ds_combined_chat_v4_val.jsonl") as f:
    val_data = [json.loads(line) for line in f]

with open("data/datasets/ds_combined_chat_v4_test.jsonl") as f:
    test_data = [json.loads(line) for line in f]

print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
# Train: 22590, Val: 2824, Test: 2824

# Augmented dataset (larger)
with open("data/datasets/ds_augmented_combined.jsonl") as f:
    augmented_data = [json.loads(line) for line in f]

print(f"Augmented samples: {len(augmented_data)}")
# Augmented samples: 23347
```

### 3. Analyze Label Distribution

```python
import json
from collections import Counter

with open("data/processed/labeled_reviewer_corpus_expanded.jsonl") as f:
    corpus = [json.loads(line) for line in f]

# Count concern types
concerns = Counter(
    s["labels"]["concern_type"]
    for s in corpus
    if "concern_type" in s.get("labels", {})
)

for concern, count in concerns.most_common():
    print(f"{concern}: {count}")

# Output:
# reproducibility_reporting: 732
# clarity_presentation: 671
# experimental_design: 511
# ablation_mechanism: 406
# novelty_positioning: 82
# baseline_comparison: 41
# generalization_scope: 24
# theoretical_validity: 13
# statistics_significance: 12
# dataset_bias_ethics_safety: 4
```

### 4. Train a Classifier (Hugging Face Example)

```python
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import json

# Load expanded concern classification dataset
data = []
with open("data/datasets/ds_concern_classification_expanded.jsonl") as f:
    for line in f:
        sample = json.loads(line)
        data.append({"text": sample["input"], "label": sample["output"]})

dataset = Dataset.from_list(data)
dataset = dataset.train_test_split(test_size=0.2)

# Prepare tokenizer and model
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(set(d["label"] for d in data))
)

# Tokenize
def tokenize(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512, padding=True)

tokenized = dataset.map(tokenize, batched=True)

# Training
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    evaluation_strategy="epoch",
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"]
)

trainer.train()
```

### 5. Use Paired Corpus for Rebuttal Analysis

```python
import json
from collections import Counter

# Load paired reviewer-author data
with open("data/processed/paired_reviewer_author_corpus.jsonl") as f:
    pairs = [json.loads(line) for line in f]

print(f"Total pairs: {len(pairs)}")
# Total pairs: 888

# Analyze response strategies
strategies = Counter(
    p["author_response"]["response_strategy"]
    for p in pairs
    if "response_strategy" in p.get("author_response", {})
)

for strategy, count in strategies.most_common():
    print(f"{strategy}: {count}")

# Output:
# editorial_only_change: 196
# justify_method_choice: 41
# reframe_contribution: 33
# acknowledge_and_fix: 32
# clarify_existing_evidence: 28
```

### 6. Parse New PRF PDFs

```python
import fitz  # PyMuPDF
import json

def parse_prf_pdf(pdf_path):
    """Parse a peer review PDF into structured segments."""
    doc = fitz.open(pdf_path)
    segments = []

    current_speaker = None
    current_text = []

    for page in doc:
        text = page.get_text()
        # Simple heuristic: detect speaker changes
        # (Use the full parser from scripts/ for production)
        for line in text.split('\n'):
            if 'Reviewer' in line or 'Editor' in line or 'Author' in line:
                if current_text:
                    segments.append({
                        "speaker": current_speaker,
                        "text": '\n'.join(current_text).strip()
                    })
                current_speaker = extract_speaker(line)
                current_text = [line]
            else:
                current_text.append(line)

    if current_text:
        segments.append({
            "speaker": current_speaker,
            "text": '\n'.join(current_text).strip()
        })

    return segments

# Usage
segments = parse_prf_pdf("data/raw/prf_pdfs/example_peer_review.pdf")
print(f"Extracted {len(segments)} segments")
```

### 7. Load Taxonomy

```python
import json

with open("taxonomy/concern_taxonomy.v1.json") as f:
    taxonomy = json.load(f)

print("Concern types:")
for ctype, info in taxonomy["concern_types"].items():
    print(f"  {ctype}: {info['description']}")
```

### 8. Full-Dimension SFT Training (Recommended)

```python
import json

# For instruction-tuning (e.g., LLaMA-3, Qwen, Mixtral):
def load_chat_dataset(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

train = load_chat_dataset("data/datasets/ds_combined_chat_v4_train.jsonl")
val = load_chat_dataset("data/datasets/ds_combined_chat_v4_val.jsonl")
test = load_chat_dataset("data/datasets/ds_combined_chat_v4_test.jsonl")

# Verify task type coverage
from collections import Counter
task_types = Counter(s["task_type"] for s in train)
print("Task type distribution:")
for task, count in task_types.most_common():
    print(f"  {task}: {count}")

# For OpenAI fine-tuning
openai_format = load_chat_dataset("data/datasets/ds_openai_finetune.jsonl")
# Save as JSONL for OpenAI upload
with open("training_data.jsonl", "w") as f:
    for item in openai_format:
        f.write(json.dumps(item) + "\n")
```

## Next Steps

- Explore `DATA.md` for detailed format specifications
- See `nature-rebuttal-lens/` for the full rebuttal analysis system
- See `openreviewer/` for model fine-tuning code
