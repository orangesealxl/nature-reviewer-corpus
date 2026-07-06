# Validation Report: Keyword-Taxonomy Labels on Reviewer Comments

**Date:** 2026-07-06 09:23:28
**Corpus:** labeled_review_corpus.jsonl

## Summary

| Metric | Value |
|--------|-------|
| Total samples | 100 |
| Successfully validated | 3 |
| Labels confirmed correct | 1 |
| Labels corrected by LLM | 2 |
| Failed validations | 97 |
| **Accuracy rate** | **33.3%** |
| **Correction rate** | **66.7%** |

## Correction Breakdown

### Corrections by Original Label

| Original Label | # Corrected |
|---------------|-------------|
| ablation_mechanism | 1 |
| baseline_comparison | 1 |

### Corrections to New Label

| Corrected Label | # Times Assigned |
|---------------|-----------------|
| clarity_presentation | 2 |

### Common Correction Pairs

| Original → Corrected | Count |
|---------------------|-------|
| ablation_mechanism -> clarity_presentation | 1 |
| baseline_comparison -> clarity_presentation | 1 |

## Detailed Corrections

### Sample 34

- **Original label:** `ablation_mechanism`
- **Corrected label:** `clarity_presentation`
- **Original tacit:** `None`
- **Corrected tacit:** `None`
- **Reasoning:** The comment points out a labeling/typographical error in a figure ('functional flows' vs 'flow shaping'), which is a presentation and clarity issue, not an ablation or mechanism analysis.
- **DOI:** 10.1038_s41467-024-49770-4_Environmental_flows_and_water_management_under_human-water_constraints

### Sample 54

- **Original label:** `baseline_comparison`
- **Corrected label:** `clarity_presentation`
- **Original tacit:** `None`
- **Corrected tacit:** `None`
- **Reasoning:** The comment addresses minor grammatical corrections and clarifies wording/phrasing in the manuscript, which directly aligns with clarity and presentation rather than comparing the work against baselines.
- **DOI:** 10.1038_s41467-024-55007-1_Competitive_co-diffusion_as_a_route_to_enhanced_step_coverage_in_chemical_vapor_

## Sample Distribution by Category

| Category | Sampled | Correct | Incorrect |
|----------|---------|---------|-----------|
| baseline_comparison | 10 | 0 | 1 |
| ablation_mechanism | 10 | 0 | 1 |
| clarity_presentation | 10 | 0 | 0 |
| dataset_bias_ethics_safety | 10 | 0 | 0 |
| experimental_design | 10 | 0 | 0 |
| generalization_scope | 10 | 0 | 0 |
| novelty_positioning | 10 | 0 | 0 |
| reproducibility_reporting | 10 | 1 | 0 |
| statistics_significance | 10 | 0 | 0 |
| theoretical_validity | 10 | 0 | 0 |

---
*Generated automatically by validate_labels.py*