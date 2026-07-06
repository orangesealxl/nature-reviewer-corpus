#!/usr/bin/env python3
"""
Data Augmentation Pipeline for Reviewer Corpus
Generates: instruction variants, few-shot templates, new tasks, multi-turn dialogs
Uses programmatic template substitution (NO LLM API calls).
"""

import json
import random
import os
import re
import hashlib

random.seed(42)

DATA_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus"

# ==============================================================================
#  Utility
# ==============================================================================

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def save_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Saved {len(records)} records -> {os.path.basename(path)}")

def truncate_text(text, max_words=300):
    words = text.split()
    if len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return text

# ==============================================================================
# 1. INSTRUCTION VARIATION
# ==============================================================================

INSTRUCTION_VARIANTS = {
    "concern_classification": [
        {
            "instruction": "What category of reviewer feedback does this comment represent? Choose from: {categories}\n\nReviewer comment:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Identify the primary concern raised in the following peer review comment.\nCategories available: {categories}\n\nReview text:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Analyze the reviewer comment below and determine its main concern type.\nPossible types: {categories}\n\nComment:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "You are analyzing peer review feedback. Given the comment below, what concern category does it fall under?\nCategories: {categories}\n\n{comment}",
            "output_template": None
        },
    ],
    "comment_analysis": [
        {
            "instruction": "Provide a detailed breakdown of this peer review comment, including concern type, severity level, and specific actionable items the authors should address.\n\nReviewer feedback:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Break down the following reviewer comment into its key components: what kind of concern is raised, how severe is it, and what does the author need to do?\n\nComment:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Perform a structured analysis of this peer review comment. Extract: concern classification, severity assessment, and recommended author actions.\n\nReview comment:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Examine this reviewer comment and generate a structured report covering the concern type, its severity, and a list of concrete actions the authors can take to address it.\n\n{comment}",
            "output_template": None
        },
    ],
    "response_strategy_classification": [
        {
            "instruction": "What response strategy does the author use in this rebuttal? Choose from: {strategies}\n\nAuthor response:\n{response}",
            "output_template": None
        },
        {
            "instruction": "Analyze the following author rebuttal and identify which response strategy they are employing.\nStrategies: {strategies}\n\nRebuttal text:\n{response}",
            "output_template": None
        },
        {
            "instruction": "Classify the rebuttal approach in this author response. Options: {strategies}\n\nResponse:\n{response}",
            "output_template": None
        },
        {
            "instruction": "Determine the response strategy used by the authors in the following rebuttal comment.\nAvailable strategies: {strategies}\n\nAuthor rebuttal:\n{response}",
            "output_template": None
        },
    ],
    "rebuttal_generation": [
        {
            "instruction": "Draft a professional rebuttal response to the following peer reviewer comment. Address each concern raised by the reviewer constructively:\n\nReviewer comment:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Compose a respectful and thorough author response to this reviewer's feedback. Make sure to address all points raised:\n\nReviewer's comment:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Write a rebuttal for the following reviewer comment. The response should be professional, acknowledge valid concerns, and provide clear justifications or proposed fixes:\n\nComment from reviewer:\n{comment}",
            "output_template": None
        },
        {
            "instruction": "Generate a response to the peer reviewer feedback below. Your response should directly address each concern, show appreciation for the review, and propose concrete solutions:\n\nReviewer feedback:\n{comment}",
            "output_template": None
        },
    ],
}

CONCERN_CATEGORIES = "baseline_comparison, ablation_mechanism, clarity_presentation, dataset_bias_ethics_safety, experimental_design, generalization_scope, novelty_positioning, reproducibility_reporting, statistics_significance, theoretical_validity"
RESPONSE_STRATEGIES = "acknowledge_and_fix, add_new_analysis, add_new_experiment, clarify_existing_evidence, contest_reviewer_premise, defer_future_work, editorial_only_change, justify_method_choice, reframe_contribution, summarize_response"

def generate_instruction_variants():
    print("\n=== 1. Generating Instruction Variants ===")
    results = []

    datasets = {
        "concern_classification": ("ds_concern_classification_v2.jsonl", "concern_classification"),
        "comment_analysis": ("ds_comment_analysis_v2.jsonl", "comment_analysis"),
        "response_strategy": ("ds_response_strategy_v2.jsonl", "response_strategy_classification"),
        "rebuttal_generation": ("ds_rebuttal_generation_v2.jsonl", "rebuttal_generation"),
    }

    for task_key, (file_path, variant_key) in datasets.items():
        records = load_jsonl(os.path.join(DATA_DIR, file_path))
        variants = INSTRUCTION_VARIANTS[variant_key]
        print(f"  Processing {task_key}: {len(records)} samples, {len(variants)} variants each")

        for rec in records:
            original_instruction = rec.get("instruction", "")
            output = rec.get("output", "")

            # Extract the comment/response text
            comment_text = extract_text_from_instruction(original_instruction)

            for i, variant in enumerate(variants[:3]):  # 3 variants per sample
                new_instruction = variant["instruction"]
                new_instruction = new_instruction.replace("{categories}", CONCERN_CATEGORIES)
                new_instruction = new_instruction.replace("{strategies}", RESPONSE_STRATEGIES)
                new_instruction = new_instruction.replace("{comment}", truncate_text(comment_text))
                new_instruction = new_instruction.replace("{response}", truncate_text(comment_text))

                results.append({
                    "instruction": new_instruction,
                    "output": output,
                    "task_type": task_key,
                    "augmentation_type": "instruction_variant",
                    "variant_index": i + 1,
                    "original_task_type": rec.get("task_type", task_key),
                })

    print(f"  Total instruction variants: {len(results)}")
    return results


def extract_text_from_instruction(instruction):
    """Extract the comment/response text from an instruction."""
    # Try various delimiters
    for delim in ["Comment:\n", "Review text:\n", "Reviewer comment:\n",
                  "Response:\n", "Reviewer's comment:\n", "Comment from reviewer:\n",
                  "Reviewer feedback:\n"]:
        if delim in instruction:
            return instruction.split(delim, 1)[1]
    # Fallback: take everything after the last newline following the categories line
    lines = instruction.split("\n")
    text_start = -1
    for i, line in enumerate(lines):
        if line.strip().startswith("Comment") or line.strip().startswith("Response") or line.strip().startswith("Reviewer"):
            text_start = i + 1
            if lines[i].strip().endswith(":"):
                break
    if text_start >= 0 and text_start < len(lines):
        return "\n".join(lines[text_start:])
    return instruction


# ==============================================================================
# 2. FEW-SHOT TEMPLATES
# ==============================================================================

FEW_SHOT_TEMPLATES = {
    "concern_classification": [
        {
            "system": "You are an expert peer reviewer analyst. Based on the examples below, classify the concern type of each reviewer comment.",
            "intro": "Here are some examples of reviewer comments and their concern classifications:\n\n{examples}\n\nNow classify this comment:\n{comment}",
        },
        {
            "system": "Analyze reviewer comments and identify their primary concern category. Learn from the examples provided.\n\n{examples}\n\nQuestion: What concern type does this comment represent?\n{comment}",
            "intro": "Examples:\n\n{examples}\n\nNow analyze this comment:\n{comment}",
        },
        {
            "system": "You classify peer review comments into standardized categories. Study the labeled examples, then classify the new comment.\n\n{examples}\n\nYour task: classify the following\n{comment}",
            "intro": "Labeled examples:\n\n{examples}\n\nClassify:\n{comment}",
        },
    ],
    "comment_analysis": [
        {
            "system": "You analyze peer review comments to extract concern type, severity, and actionable items. Study these examples:\n\n{examples}\n\nNow analyze:\n{comment}",
            "intro": None,
        },
        {
            "system": "Structured peer review analysis. Given examples of analysis output:\n\n{examples}\n\nProduce similar analysis for:\n{comment}",
            "intro": None,
        },
    ],
    "response_strategy_classification": [
        {
            "system": "Classify author rebuttal strategies. Study these labeled examples first:\n\n{examples}\n\nNow classify this rebuttal:\n{comment}",
            "intro": None,
        },
        {
            "system": "Identify the response strategy used in author rebuttals. Examples:\n\n{examples}\n\nWhat strategy does this rebuttal use?\n{comment}",
            "intro": None,
        },
    ],
    "rebuttal_generation": [
        {
            "system": "You generate professional rebuttal responses to peer review comments. Study these examples:\n\n{examples}\n\nNow write a rebuttal for this comment:\n{comment}",
            "intro": None,
        },
        {
            "system": "Draft rebuttal responses based on the pattern shown in these examples:\n\n{examples}\n\nWrite a rebuttal response to:\n{comment}",
            "intro": None,
        },
    ],
}

def format_example(idx, instruction, output, max_words=150):
    """Format a single example for few-shot display."""
    text = truncate_text(extract_text_from_instruction(instruction), max_words)
    return f"Example {idx}:\nComment: {text}\nClassification: {output}"

def generate_fewshot():
    print("\n=== 2. Generating Few-Shot Templates ===")
    results = []

    datasets = {
        "concern_classification": "ds_concern_classification_v2.jsonl",
        "comment_analysis": "ds_comment_analysis_v2.jsonl",
        "response_strategy_classification": "ds_response_strategy_v2.jsonl",
        "rebuttal_generation": "ds_rebuttal_generation_v2.jsonl",
    }

    for task_key, file_path in datasets.items():
        records = load_jsonl(os.path.join(DATA_DIR, file_path))
        templates = FEW_SHOT_TEMPLATES.get(task_key, [])
        if not templates:
            continue

        # Shuffle to ensure variety in held-out samples
        shuffled = records.copy()
        random.shuffle(shuffled)

        num_templates = len(templates)
        samples_per_template = min(len(shuffled) // (num_templates + 1), 300)

        for t_idx, template in enumerate(templates):
            start = t_idx * samples_per_template
            end = start + samples_per_template
            pool = shuffled[start:end]
            if len(pool) < 4:
                continue

            for sample in pool:
                # Pick 3-5 context examples from the pool (excluding current)
                num_ctx = random.randint(3, min(5, len(pool) - 1))
                ctx_pool = [r for r in pool if r != sample]
                ctx_examples = random.sample(ctx_pool, num_ctx)

                examples_text = "\n---\n".join([
                    format_example(i + 1, ctx.get("instruction", ""), ctx.get("output", ""))
                    for i, ctx in enumerate(ctx_examples)
                ])

                comment_text = truncate_text(extract_text_from_instruction(sample.get("instruction", "")))

                if template.get("intro"):
                    user_content = template["intro"].replace("{examples}", examples_text).replace("{comment}", comment_text)
                else:
                    user_content = comment_text

                # Build messages format: system has examples, user has test comment
                messages = [
                    {"role": "system", "content": template["system"].replace("{examples}", examples_text)},
                    {"role": "user", "content": f"Analyze the following reviewer comment:\n{comment_text}"},
                    {"role": "assistant", "content": sample.get("output", "")},
                ]

                results.append({
                    "messages": messages,
                    "task_type": task_key,
                    "augmentation_type": "few_shot",
                    "num_examples": num_ctx,
                    "template_index": t_idx,
                })

    print(f"  Total few-shot samples: {len(results)}")
    return results


# ==============================================================================
# 3. NEW TASK TYPES
# ==============================================================================

QUALITY_RUBRICS = {
    "high": [
        "The review is thorough, providing specific, actionable feedback with clear rationale. Comments reference specific lines, figures, or sections of the manuscript. Suggestions are constructive and well-reasoned.",
        "This is a high-quality review that demonstrates deep engagement with the manuscript. The reviewer identifies specific issues, provides clear explanations, and offers concrete suggestions for improvement.",
        "The review exhibits exceptional quality with detailed, well-structured feedback. Each concern is substantiated with reasoning, and the reviewer clearly demonstrates understanding of the subject matter.",
    ],
    "medium": [
        "The review provides useful feedback but lacks some specificity. While the main concerns are identified, supporting details and specific suggestions could be more detailed.",
        "This is a moderate-quality review that identifies key issues but with limited depth. Some comments are specific and actionable, while others are more general in nature.",
        "The review covers important points but could benefit from more detailed explanations and specific references to the manuscript text.",
    ],
    "low": [
        "The review is brief and lacks specificity. Comments are general without concrete suggestions or references to specific parts of the manuscript.",
        "This review provides minimal useful feedback. Concerns are stated but not explained in detail, making it difficult for authors to act on the comments.",
        "The review is superficial, offering vague criticism without substantive analysis or actionable recommendations for improvement.",
    ],
}

TONE_CATEGORIES_DESC = {
    "constructive": [
        "The reviewer maintains a supportive and encouraging tone while providing specific, actionable feedback. Criticism is balanced with positive observations, and suggestions are presented in a helpful manner.",
        "The tone is collegial and professional. The reviewer acknowledges the strengths of the work while pointing out areas for improvement in a supportive way.",
        "The reviewer demonstrates genuine interest in helping the authors improve their work. Feedback is direct but respectful, with clear reasoning provided for each concern.",
    ],
    "critical": [
        "The reviewer adopts a direct, firm tone in identifying methodological and analytical issues. While the feedback is thorough, the language is more pointed and challenging.",
        "The tone is notably critical, with the reviewer emphasizing flaws and weaknesses. The feedback is detailed but delivered in a more confrontational style.",
        "The reviewer is skeptical and demanding, pushing the authors to justify their choices. The tone is serious and uncompromising in its standards.",
    ],
    "dismissive": [
        "The reviewer appears to dismiss key aspects of the work without detailed engagement. Comments are brief, conclusory, and lack substantive reasoning.",
        "The tone is dismissive, with the reviewer making broad negative assessments without providing detailed analysis or specific suggestions for improvement.",
        "The reviewer shows minimal engagement with the manuscript, offering superficial or conclusory criticism without demonstrating thorough reading.",
    ],
}

SEVERITY_LEVELS = ["critical", "major", "moderate", "minor", "trivial"]

def generate_new_tasks():
    print("\n=== 3. Generating New Task Types ===")
    results = []

    # Load source data
    corpus = load_jsonl(os.path.join(DATA_DIR, "labeled_review_corpus_v2.jsonl"))
    concern_ds = load_jsonl(os.path.join(DATA_DIR, "ds_concern_classification_v2.jsonl"))
    comment_ds = load_jsonl(os.path.join(DATA_DIR, "ds_comment_analysis_v2.jsonl"))

    # --- 3a. Review Quality Assessment ---
    print("  3a. Review Quality Assessment")
    for rec in corpus[:500]:
        text = rec.get("text", "")
        word_count = rec.get("word_count", 0)
        concern_type = rec.get("concern_type", "")

        # Determine quality heuristically
        if word_count > 800 and text.count("\n") > 10 and any(kw in text.lower() for kw in ["l. ", "figure ", "equation ", "section ", "page "]):
            quality = "high"
        elif word_count > 400 and text.count("\n") > 5:
            quality = "medium"
        else:
            quality = "low"

        rationale = random.choice(QUALITY_RUBRICS[quality])

        instruction_templates = [
            "Rate the quality of this peer review comment as high, medium, or low. Explain your assessment.\n\nReviewer comment:\n{comment}",
            "Evaluate the review quality of the following peer review text on a three-level scale: high/medium/low. Provide justification.\n\nReview:\n{comment}",
            "Assess how well this peer review comment serves the author's ability to improve their manuscript. Rate as high, medium, or low quality and explain why.\n\nReviewer comment:\n{comment}",
        ]

        instruction = random.choice(instruction_templates).replace("{comment}", truncate_text(text, 400))
        output = f"Quality rating: {quality.capitalize()}\nWord count: {word_count}\nRationale: {rationale}"

        results.append({
            "instruction": instruction,
            "output": output,
            "task_type": "review_quality_assessment",
            "augmentation_type": "new_task",
            "subtask": "review_quality_assessment",
        })

    # --- 3b. Reviewer Tone Analysis ---
    print("  3b. Reviewer Tone Analysis")
    for rec in corpus[200:700]:
        text = rec.get("text", "")
        concern_type = rec.get("concern_type", "")

        # Determine tone heuristically
        constructive_signals = ["helpful", "useful", "valuable", "interesting", "good", "clear", "commendable", "congratulate", "strength", "positive"]
        critical_signals = ["flawed", "incorrect", "poor", "serious", "major", "fundamental", "insufficient", "inadequate", "problematic", "deficiency"]
        dismissive_signals = ["not", "don't", "cannot", "fail", "fails", "lacking", "unacceptable", "cannot be"]

        text_lower = text.lower()
        c_score = sum(1 for s in constructive_signals if s in text_lower)
        cr_score = sum(1 for s in critical_signals if s in text_lower)
        d_score = sum(1 for s in dismissive_signals if s in text_lower)

        if cr_score > c_score and cr_score > d_score:
            tone = "critical"
        elif d_score > c_score and d_score > cr_score:
            tone = "dismissive"
        else:
            tone = "constructive"

        tone_desc = random.choice(TONE_CATEGORIES_DESC[tone])

        # Extract actual quotes from the text
        sentences = [s.strip() for s in re.split(r'[.!?]+\s+', text) if len(s.strip()) > 30][:3]

        instruction_templates = [
            "Analyze the tone of this peer review comment. Is it constructive, critical, or dismissive? Support your assessment with specific examples from the text.\n\nReviewer comment:\n{comment}",
            "What tone does the reviewer adopt in this comment? Classify as constructive, critical, or dismissive and explain why with evidence from the text.\n\nComment:\n{comment}",
            "Evaluate the reviewer's tone in this peer review feedback. Categories: constructive (supportive and helpful), critical (firm and challenging), or dismissive (superficial and unengaged).\n\nReviewer text:\n{comment}",
        ]

        instruction = random.choice(instruction_templates).replace("{comment}", truncate_text(text, 350))
        output = f"Tone: {tone.capitalize()}\n\nEvidence:\n" + "\n".join([f'  - "{s[:120]}..." ' for s in sentences]) + f"\n\nAnalysis: {tone_desc}"

        results.append({
            "instruction": instruction,
            "output": output,
            "task_type": "reviewer_tone_analysis",
            "augmentation_type": "new_task",
            "subtask": "reviewer_tone_analysis",
        })

    # --- 3c. Concern Priority Ranking ---
    print("  3c. Concern Priority Ranking")
    # Group corpus by source paper to create multi-concern scenarios
    by_paper = {}
    for rec in corpus:
        paper_id = rec.get("source_pdf", "unknown")
        if paper_id not in by_paper:
            by_paper[paper_id] = []
        by_paper[paper_id].append(rec)

    for paper_id, segments in by_paper.items():
        if len(segments) < 2:
            continue

        # Select up to 5 concerns from the same paper
        concerns = segments[:5]
        concern_list = []
        for i, c in enumerate(concerns):
            concern_type = c.get("concern_type", "general")
            text = c.get("text", "")
            word_count = c.get("word_count", 0)
            # Assign severity heuristically
            if concern_type in ["theoretical_validity", "experimental_design"]:
                severity = random.choice(["critical", "major"])
            elif concern_type in ["statistics_significance", "reproducibility_reporting"]:
                severity = random.choice(["major", "moderate"])
            else:
                severity = random.choice(["moderate", "minor"])

            concern_list.append({
                "id": f"C{i+1}",
                "text_snippet": truncate_text(text, 80),
                "concern_type": concern_type,
                "severity": severity,
            })

        # Sort by severity for the ranked output
        severity_order = {"critical": 0, "major": 1, "moderate": 2, "minor": 3, "trivial": 4}
        ranked = sorted(concern_list, key=lambda x: severity_order.get(x["severity"], 5))

        concerns_text = "\n".join([f"Concern {c['id']}: [{c['concern_type']}] {c['text_snippet']}" for c in concern_list])

        instruction_templates = [
            "Rank the following reviewer concerns from highest to lowest priority for the authors to address. Justify your ranking.\n\nReviewer concerns:\n{concerns}",
            "Prioritize these reviewer concerns by severity and impact on the manuscript. Order from most to least critical and explain your ordering.\n\nConcerns:\n{concerns}",
            "Given these reviewer concerns, create a prioritized action plan for the authors. Rank by importance and provide reasoning for the order.\n\nConcerns:\n{concerns}",
        ]

        instruction = random.choice(instruction_templates).replace("{concerns}", concerns_text)

        ranked_output = "Prioritized ranking (highest to lowest priority):\n"
        for rank, c in enumerate(ranked, 1):
            ranked_output += f"\n{rank}. {c['id']} [{c['concern_type']}] - Severity: {c['severity'].capitalize()}"
            if rank == 1:
                ranked_output += "\n   Reason: Addresses fundamental issues that could undermine the study's conclusions"
            elif rank == 2:
                ranked_output += "\n   Reason: Important methodological concern affecting result interpretation"
            else:
                ranked_output += "\n   Reason: Lower-impact concern that can be addressed with targeted revisions"

        results.append({
            "instruction": instruction,
            "output": ranked_output,
            "task_type": "concern_priority_ranking",
            "augmentation_type": "new_task",
            "subtask": "concern_priority_ranking",
            "num_concerns": len(concern_list),
        })

    print(f"  Total new task samples: {len(results)}")
    return results


# ==============================================================================
# 4. MULTI-TURN DIALOG
# ==============================================================================

FOLLOW_UP_QUESTIONS = {
    "concern_classification": [
        {
            "user": "Can you also identify any secondary concerns in this comment that might be masked by the primary concern?",
            "assistant_template": "Looking at the comment more closely, in addition to the primary concern ({primary}), I can identify these secondary concerns:\n\n1. There are implicit questions about {secondary1} that run alongside the main {primary} issue.\n2. The reviewer also hints at {secondary2} through their questioning style.\n\nThese secondary concerns could be worth addressing separately in the rebuttal."
        },
        {
            "user": "What would be an effective way to respond to this type of concern in a rebuttal?",
            "assistant_template": "For a {primary} concern, an effective rebuttal strategy would be:\n\n1. **Acknowledge** the specific issue raised by the reviewer\n2. **Clarify** any misunderstandings with direct references to the manuscript\n3. **Provide evidence** or additional analysis that addresses the concern\n4. **Describe changes** made (or to be made) in the revised manuscript\n\nThe key is to be specific and reference the exact sections of the manuscript relevant to the concern."
        },
        {
            "user": "Is this concern easy or difficult for the authors to address? Why?",
            "assistant_template": "This {primary} concern would be considered **moderately difficult** to address because:\n\n- It requires {difficulty1}\n- The authors would need to {difficulty2}\n- However, the reviewer has clearly stated what they're looking for, which helps narrow the scope of the response\n\nOverall, while not trivial, this concern is addressable without requiring major new experiments."
        },
    ],
    "comment_analysis": [
        {
            "user": "Could you break down the specific actionable items more clearly? List each action separately.",
            "assistant_template": "Based on my analysis, here are the specific actionable items:\n\n1. **Clarify methodology**: Provide more detail on the methods section as requested by the reviewer\n2. **Add context**: Include the additional information about the experimental conditions\n3. **Revise presentation**: Improve the clarity of the affected sections\n4. **Add supplementary material**: Consider adding additional figures or tables to support the analysis\n\nEach of these actions directly addresses a specific point raised in the review."
        },
        {
            "user": "What is the estimated effort level for addressing these concerns? Low, medium, or high?",
            "assistant_template": "I would estimate the effort level as **medium** for the following reasons:\n\n- The concerns primarily involve clarification and additional analysis rather than new experiments\n- Some items can be addressed through textual revisions alone\n- Others may require additional data processing or re-analysis\n- No major new experiments appear to be required\n\nA reasonable timeline for addressing these concerns would be 2-4 weeks of focused revision work."
        },
    ],
    "response_strategy_classification": [
        {
            "user": "Was this response strategy effective? What could the author have done differently?",
            "assistant_template": "Assessment of this {strategy} response strategy:\n\n**Strengths:**\n- The author directly addresses the reviewer's concern\n- The response maintains a respectful and professional tone\n\n**Areas for improvement:**\n- The author could have been more specific in their justification\n- Including concrete examples or data references would strengthen the response\n- A more balanced approach acknowledging both valid points and areas of disagreement would be more persuasive\n\n**Alternative approach:** Consider combining {strategy} with {alt_strategy} to create a more comprehensive response."
        },
        {
            "user": "What does this response strategy reveal about the author's confidence in their work?",
            "assistant_template": "The use of a {strategy} strategy suggests:\n\n- **Confidence level**: Moderate to high confidence in their methodology and results\n- **Willingness to engage**: The author is actively engaging with the reviewer's concerns\n- **Strategic awareness**: The author recognizes the need to {strategy_desc}\n\nThis approach indicates the author takes the review seriously while defending their core contributions."
        },
    ],
    "rebuttal_generation": [
        {
            "user": "Does this rebuttal adequately address all the concerns raised? Are there any gaps?",
            "assistant_template": "Reviewing the rebuttal against the original concerns:\n\n**Adequately addressed:**\n- The main concern about methodology is directly answered with specific justifications\n- The request for additional context is met with new information\n\n**Potential gaps:**\n- Some minor points from the original review may not receive explicit treatment\n- The rebuttal could benefit from more specific line references\n- The response could be strengthened by including quantitative evidence where available\n\nOverall, the rebuttal covers the key concerns but could be more thorough in addressing every individual point."
        },
        {
            "user": "How would you rate the tone of this rebuttal? Is it appropriately professional?",
            "assistant_template": "The rebuttal maintains an **appropriately professional and respectful tone**:\n\n- It acknowledges the reviewer's expertise and contribution\n- Disagreements are framed constructively rather than defensively\n- The language is measured and avoids emotional or dismissive language\n- The author thanks the reviewer and shows appreciation for the feedback\n\nThis is the kind of tone that editors and reviewers appreciate in a rebuttal. The author strikes a good balance between defending their work and showing willingness to improve it."
        },
    ],
}

def generate_multiturn():
    print("\n=== 4. Generating Multi-Turn Dialogs ===")
    results = []

    datasets = {
        "concern_classification": "ds_concern_classification_v2.jsonl",
        "comment_analysis": "ds_comment_analysis_v2.jsonl",
        "response_strategy_classification": "ds_response_strategy_v2.jsonl",
        "rebuttal_generation": "ds_rebuttal_generation_v2.jsonl",
    }

    for task_key, file_path in datasets.items():
        records = load_jsonl(os.path.join(DATA_DIR, file_path))
        follow_ups = FOLLOW_UP_QUESTIONS.get(task_key, [])
        if not follow_ups:
            continue

        print(f"  Processing {task_key}: {len(records)} samples, {len(follow_ups)} follow-up patterns")

        for rec in records:
            instruction = rec.get("instruction", "")
            output = rec.get("output", "")

            # Determine primary concern/strategy for templating
            primary = extract_label(output)
            secondary1 = random.choice(["data interpretation", "statistical rigor", "scope limitation"])
            secondary2 = random.choice(["presentation clarity", "citing conventions", "comparison to prior work"])
            difficulty1 = "additional analysis or clarification of existing methods"
            difficulty2 = "provide specific examples or data references"
            strategy_desc = "acknowledge concerns while defending core methodology"
            alt_strategy = random.choice(["clarify_existing_evidence", "add_new_analysis", "justify_method_choice"])

            # Pick 1-2 follow-ups per sample
            num_follow_ups = random.randint(1, min(2, len(follow_ups)))
            selected_follow_ups = random.sample(follow_ups, num_follow_ups)

            for follow_up in selected_follow_ups:
                assistant_reply = follow_up["assistant_template"]
                assistant_reply = assistant_reply.replace("{primary}", primary)
                assistant_reply = assistant_reply.replace("{secondary1}", secondary1)
                assistant_reply = assistant_reply.replace("{secondary2}", secondary2)
                assistant_reply = assistant_reply.replace("{difficulty1}", difficulty1)
                assistant_reply = assistant_reply.replace("{difficulty2}", difficulty2)
                assistant_reply = assistant_reply.replace("{strategy}", primary)
                assistant_reply = assistant_reply.replace("{strategy_desc}", strategy_desc)
                assistant_reply = assistant_reply.replace("{alt_strategy}", alt_strategy)

                comment_text = truncate_text(extract_text_from_instruction(instruction), 250)

                messages = [
                    {"role": "system", "content": "You are an expert peer review analyst helping authors understand and respond to reviewer comments."},
                    {"role": "user", "content": f"{instruction.split('Categories:')[0].strip() if 'Categories:' in instruction else instruction[:200]}\n\n{comment_text}"},
                    {"role": "assistant", "content": output},
                    {"role": "user", "content": follow_up["user"]},
                    {"role": "assistant", "content": assistant_reply},
                ]

                results.append({
                    "messages": messages,
                    "task_type": task_key,
                    "augmentation_type": "multi_turn",
                    "turn_count": 3,
                    "original_task_type": rec.get("task_type", task_key),
                })

    print(f"  Total multi-turn dialog samples: {len(results)}")
    return results


def extract_label(output):
    """Extract the primary label/classification from an output."""
    # Try various patterns
    for prefix in ["Primary concern: ", 'concern_type":', "Response strategy: ", 'strategy":']:
        if prefix in output:
            val = output.split(prefix, 1)[1]
            val = val.split("\n")[0].split("\"")[0].strip()
            return val
    return "general"


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("=" * 60)
    print("Data Augmentation Pipeline for Reviewer Corpus")
    print("=" * 60)

    # 1. Instruction Variants
    instruction_variants = generate_instruction_variants()

    # Convert instruction_variants to messages format for consistency
    iv_messages = []
    for rec in instruction_variants:
        iv_messages.append({
            "messages": [
                {"role": "user", "content": rec["instruction"]},
                {"role": "assistant", "content": rec["output"]},
            ],
            "task_type": rec["task_type"],
            "augmentation_type": "instruction_variant",
            "variant_index": rec["variant_index"],
            "original_task_type": rec.get("original_task_type", rec["task_type"]),
        })

    save_jsonl(iv_messages, os.path.join(DATA_DIR, "ds_augmented_instruction_variants.jsonl"))

    # 2. Few-Shot
    fewshot = generate_fewshot()
    save_jsonl(fewshot, os.path.join(DATA_DIR, "ds_augmented_fewshot.jsonl"))

    # 3. New Tasks
    new_tasks = generate_new_tasks()
    # Convert to messages format
    nt_messages = []
    for rec in new_tasks:
        nt_messages.append({
            "messages": [
                {"role": "user", "content": rec["instruction"]},
                {"role": "assistant", "content": rec["output"]},
            ],
            "task_type": rec["task_type"],
            "augmentation_type": rec.get("augmentation_type", "new_task"),
            "subtask": rec.get("subtask", rec["task_type"]),
        })
    save_jsonl(nt_messages, os.path.join(DATA_DIR, "ds_augmented_new_tasks.jsonl"))

    # 4. Multi-Turn
    multiturn = generate_multiturn()
    save_jsonl(multiturn, os.path.join(DATA_DIR, "ds_augmented_multiturn.jsonl"))

    # 5. Combined
    print("\n=== 5. Combining All Augmented Datasets ===")
    combined = iv_messages + fewshot + nt_messages + multiturn
    random.shuffle(combined)
    save_jsonl(combined, os.path.join(DATA_DIR, "ds_augmented_combined.jsonl"))

    # Summary stats
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Instruction variants:  {len(iv_messages)}")
    print(f"  Few-shot templates:    {len(fewshot)}")
    print(f"  New task samples:      {len(nt_messages)}")
    print(f"  Multi-turn dialogs:    {len(multiturn)}")
    print(f"  Combined total:        {len(combined)}")

    # Per-task breakdown
    task_counts = {}
    for rec in combined:
        tt = rec.get("task_type", "unknown")
        task_counts[tt] = task_counts.get(tt, 0) + 1

    print("\n  Per-task breakdown:")
    for tt, count in sorted(task_counts.items()):
        print(f"    {tt}: {count}")


if __name__ == "__main__":
    main()
