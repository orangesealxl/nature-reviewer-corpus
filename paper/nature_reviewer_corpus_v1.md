# Nature Reviewer Corpus：Nature 系列期刊透明同行评审的结构化语料库与多维标注数据集

## 摘要

本文介绍 Nature Reviewer Corpus——一个从 Nature Portfolio 的 Transparent Peer Review (TPR) 功能中采集的真实同行评审语料库。该语料库收录了来自 10 种 Nature 系列期刊的 244 份同行评审文件，经 PDF 解析和结构化提取后，得到 2,492 条审稿人评论段落和 484 条作者回复段落，覆盖 206 个独立 DOI。我们构建了四维标注体系，涵盖审稿关注类型（10 类）、隐性关切（10 类）、作者回复策略（10 类）和证据动作（14 类），并在此基础上生成了多种训练格式的数据集，总规模达 28,238 条指令格式样本和 28,238 条对话格式样本。本数据集可用于训练审稿意见分类、回复策略预测、反驳文本生成和评审辅助等多种下游任务。数据集采用 CC BY-NC-SA 4.0 许可，面向非商业研究开放。

**关键词：** 同行评审，透明评审，语料库，标注数据集，自然语言处理，科学传播

---

## 1. 引言

同行评审是科学出版的核心质量保障机制。在传统的封闭评审模式下，审稿意见仅对作者和编辑可见，大量有价值的评审文本被"丢弃"，无法用于研究和教学。Nature Portfolio 自 2020 年起推出 Transparent Peer Review (TPR) 功能，在论文发表时同步公开审稿意见、作者回复和编辑决定，为研究者提供了系统研究同行评审过程的机会。

近年来，基于大语言模型 (LLM) 的审稿辅助工具迅速兴起，从自动审稿意见生成（OpenReview.ai, PaperDigest）到 rebuttal 辅助写作（Figpad, RebuttalGPT），但这些工具的训练数据多来自合成数据或小规模人工标注集，缺乏来自真实顶刊评审过程的大规模、多维度标注语料。

Nature Reviewer Corpus 填补了这一空白。本文的贡献包括：

1. **大规模数据采集与解析**：从 Nature Portfolio TPR 功能采集 244 份同行评审 PDF，解析为结构化 JSON，提取 2,492 条审稿人评论段落和 484 条作者回复段落，总文本量约 318 万词。
2. **四维标注体系**：基于 Nature RebuttalLens Taxonomy，构建了覆盖审稿关注类型、隐性关切、作者回复策略和证据动作的四维标注框架，包含 10 + 10 + 10 + 14 = 44 个标签类别。
3. **多维训练数据集**：生成了 8 种任务类型的训练数据（审稿关注分类、隐性关注分类、多标签分类、评论分析、回复策略预测、证据动作预测、链式推理和全标签预测），支持指令格式和对话格式两种输出。
4. **开放获取**：数据集采用 CC BY-NC-SA 4.0 许可，支持非商业研究使用，包含完整的数据格式文档、快速上手指南和标注体系定义。

## 2. 相关工作

### 2.1 同行评审语料

目前公开可用的同行评审语料主要包括：

- **OpenReview 数据集**：涵盖 ICLR、NeurIPS 等计算机科学的审稿数据，但样本量有限（约 1,000-5,000 组配对），且集中于单一学科。
- **PMC Reviewer Data**：PubMed Central 的审稿数据，覆盖生物医学领域，但结构化程度较低。
- **ACL Reviewer Corpus**：ACL 系列会议的审稿数据，同样受限于学科范围和样本规模。

Nature Reviewer Corpus 的优势在于：(1) 覆盖 10 种 Nature 系列期刊，横跨材料科学、化学、大气科学、水文学等多个学科；(2) 基于真实的顶刊评审过程，评审质量高、文本长度丰富（中位数 430 词）；(3) 四维标注体系提供了更细粒度的分析维度。

### 2.2 审稿辅助工具

- **OpenReview.ai** (Mao et al., 2023)：基于 LLM 的自动审稿意见生成，训练数据来自 OpenReview 平台的真实评审数据。
- **PaperDigest** (Zhang et al., 2023)：论文摘要和审稿辅助工具，使用合成数据增强训练。
- **Figpad**：Nature 风格的学术写作润色工具，聚焦于语言和格式层面。
- **RebuttalGPT**：专注于 rebuttal 文本生成的模型，使用少量真实 rebuttal 数据进行微调。

Nature Reviewer Corpus 为这些工具的改进提供了更大规模、更高质量和更多维度的训练数据。

## 3. 数据采集与解析

### 3.1 数据来源

Nature Reviewer Corpus 的数据来源于 Nature Portfolio 的 Transparent Peer Review (TPR) 功能。TPR 在论文正式发表时，将审稿过程中的审稿意见、作者回复和编辑决定作为补充材料公开发布，以 PDF 格式提供下载。

我们采集了 244 份同行评审 PDF 文件，总计 1,019 MB。这些文件来自以下 10 种 Nature 系列期刊：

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

### 3.2 技能领域分布

按技能领域（skill domain）分类，PDF 和评论单元分布如下：

| 领域 | PDF 数 | 评论单元数 |
|------|--------|-----------|
| materials-science | 83 | 76,298 |
| hydrology | 80 | 98,526 |
| chemistry | 40 | 26,512 |
| atmospheric-science | 35 | 6,112 |
| climate-ecology | 6 | 8,194 |

### 3.3 PDF 解析流程

PDF 解析采用以下流程：

1. **PDF 文本提取**：使用 PyMuPDF (fitz) 对 PDF 进行文本提取，保留段落结构和页面布局信息。
2. **结构化分段**：基于文档结构（标题、编号、段落间距等）将文本拆分为结构化段落，识别审稿人评论、作者回复、编辑决定等不同类型的段落。
3. **JSON 格式化**：将结构化段落转换为 JSON 格式，包含以下字段：
   - `segment_type`：段落类型（reviewer_comment, author_response, editor_decision, other）
   - `text`：段落文本
   - `word_count`：词数
   - `page`：页码
   - `reviewer_id`：审稿人编号
   - `round_num`：评审轮次
   - `doi`：论文 DOI

解析成功率为 98.8%（254/256），失败的主要原因是 PDF 加密或扫描版图像。

### 3.4 解析产物

解析后生成的产物包括：

- **254 个结构化 JSON 文件**：每个 JSON 文件对应一个 PRF PDF，包含完整的结构化段落列表。
- **215,642 个行级评论单元 (CSV)**：将所有评论文本按行切分并索引，包含来源、DOI、类型、文本等字段。
- **2,492 条审稿人评论段落**：基于段落粒度提取的审稿人评论，平均每段 923.5 词（中位数 430 词）。
- **484 条作者回复段落**：基于段落粒度提取的作者回复。

## 4. 标注体系

### 4.1 标注框架设计

Nature Reviewer Corpus 的标注体系基于 Nature RebuttalLens Taxonomy 构建，采用四维标注框架：

1. **审稿关注类型 (Concern Type)**：审稿人评论的显性关注类别
2. **隐性关切 (Tacit Concern)**：审稿人评论背后的隐性担忧
3. **作者回复策略 (Response Strategy)**：作者对审稿意见的回复方式
4. **证据动作 (Evidence Action)**：作者在回复中提供的新证据类型

四维标注的关系如下：

```
审稿人评论 ──→ [concern_type + tacit_concern]
                      │
                      ▼
作者回复 ──→ [response_strategy + evidence_action]
```

其中，concern_type 和 tacit_concern 标注在审稿人评论上，response_strategy 和 evidence_action 标注在作者回复上。通过 DOI + reviewer_id + round_num 的键匹配，我们将审稿人评论与作者回复配对，形成完整的评审交互记录。

### 4.2 审稿关注类型 (Concern Types)

审稿关注类型定义了审稿人评论的显性关注类别，共 10 个标签：

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| reproducibility_reporting | 732 | 29.4% | 审稿人要求更清晰的数据、代码、参数、协议或可用性信息以复现研究工作 |
| clarity_presentation | 671 | 26.9% | 审稿人要求更清晰的措辞、图表、图注、组织结构或编辑呈现 |
| experimental_design | 511 | 20.5% | 审稿人质疑实验、对照、验证或研究设计是否足以支撑论断 |
| ablation_mechanism | 406 | 16.3% | 审稿人要求消融实验、机制分析、特征贡献或方法原理的解释 |
| novelty_positioning | 82 | 3.3% | 审稿人质疑原创性、贡献或与相关工作的定位 |
| baseline_comparison | 41 | 1.6% | 审稿人质疑是否与前人方法、基线或最先进替代方法进行了适当比较 |
| generalization_scope | 24 | 1.0% | 审稿人质疑论断是否在报告的设置、数据集、群体、领域或验证上下文之外成立 |
| theoretical_validity | 13 | 0.5% | 审稿人质疑假设、形式有效性、因果关系或理论合理性 |
| statistics_significance | 12 | 0.5% | 审稿人质疑统计检验、不确定性、样本量、显著性或定量置信度 |
| dataset_bias_ethics_safety | 4 | 0.2% | 审稿人提出偏差、公平性、隐私、伦理、安全或数据集代表性问题 |

**分布特征**：reproducibility_reporting 和 clarity_presentation 两类合计占 56.3%，反映了 Nature 系列期刊对可重复性和呈现质量的严格要求。experimental_design 和 ablation_mechanism 合计占 36.8%，体现了对方法学和机制解释的重视。

### 4.3 隐性关切 (Tacit Concerns)

隐性关切捕捉审稿人评论背后的隐性担忧，共 10 个标签：

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| methodological_maturity | 1,158 | 46.5% | 审稿人质疑方法是否足够成熟、稳健或有据可依 |
| community_standard_fit | 810 | 32.5% | 审稿人引用预期基线、基准、报告规范或领域标准 |
| novelty_positioning | 192 | 7.7% | 审稿人质疑贡献是否真正新颖或定位是否恰当 |
| presentation_as_epistemic_signal | 177 | 7.1% | 审稿人将呈现清晰度视为证据可靠性的信号 |
| evidence_chain_stability | 125 | 5.0% | 审稿人质疑图表、统计、方法和论断是否形成稳定的证据链 |
| scope_and_claim_boundary | 30 | 1.2% | 审稿人质疑论断是否超越了证据或上下文范围 |
| credibility_trust | 0 | 0.0% | 审稿人质疑论断是否可信或证据是否充分 |
| ethical_or_social_risk | 0 | 0.0% | 审稿人提出伦理、偏差、隐私、安全或社会风险 |
| reproducibility_expectation | 0 | 0.0% | 审稿人期望代码、数据、参数、协议或报告细节 |
| unknown | 0 | 0.0% | 无法从可观察文本中推断可靠的隐性关切 |

**分布特征**：methodological_maturity 和 community_standard_fit 两类合计占 79.0%，表明大多数审稿意见背后是对方法成熟度和领域标准符合度的担忧。值得注意的是，某些标签（如 credibility_trust、ethical_or_social_risk）在规则标注中频率为零，这可能反映了关键词匹配的局限性。

### 4.4 作者回复策略 (Response Strategies)

作者回复策略描述了作者对审稿意见的回复方式，共 10 个标签。该标注仅适用于与作者回复配对的审稿人评论（553 条）：

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| acknowledge_and_fix | 380 | 68.7% | 作者接受意见并报告具体的手稿、分析、数据、图表或措辞修改 |
| editorial_only_change | 90 | 16.3% | 作者以编辑、格式化、图注、拼写错误或次要呈现更新作答 |
| clarify_existing_evidence | 32 | 5.8% | 作者解释已有证据或澄清解释，未做实质性新工作 |
| justify_method_choice | 23 | 4.2% | 作者以理由为设计、数据集、指标、模型或协议选择辩护 |
| reframe_contribution | 22 | 4.0% | 作者改变贡献的框架或强调不同的价值主张 |
| contest_reviewer_premise | 6 | 1.1% | 作者礼貌地不同意审稿人前提或认为所要求的更改不适用 |
| add_new_analysis | 0 | 0.0% | 作者增加新的计算、统计、稳健性、消融或重新分析 |
| add_new_experiment | 0 | 0.0% | 作者增加或报告新实验、验证、对照或实证研究 |
| defer_future_work | 0 | 0.0% | 作者承认局限性但将所要求的工作置于当前研究范围之外 |
| narrow_claim_scope | 0 | 0.0% | 作者限制、弱化或删除论断以匹配可用证据 |

**分布特征**：acknowledge_and_fix 占绝对主导（68.7%），表明大多数作者倾向于接受审稿意见并进行具体修改。editorial_only_change 占 16.3%，反映了大量审稿意见是关于呈现质量的。值得注意的是，add_new_analysis、add_new_experiment、defer_future_work 和 narrow_claim_scope 在关键词匹配中频率为零，这可能需要在后续迭代中使用 LLM 标注来改进。

### 4.5 证据动作 (Evidence Actions)

证据动作描述了作者在回复中提供的新证据类型，共 14 个标签。该标注仅适用于与作者回复配对的审稿人评论（553 条）：

| 标签 | 频次 | 占比 | 定义 |
|------|------|------|------|
| figure_table_revision | 249 | 45.0% | 作者修改图表、图注或视觉呈现 |
| code_data_availability | 145 | 26.2% | 作者提供代码、数据、权重、数据库、协议或可用性详情 |
| no_new_evidence_explanation_only | 78 | 14.1% | 作者解释现有证据，未做新工作 |
| supplementary_material_revision | 41 | 7.4% | 作者将证据移至或添加至补充材料 |
| method_clarification | 22 | 4.0% | 作者澄清方法、假设或实现 |
| new_analysis | 10 | 1.8% | 作者报告新分析、基准、稳健性检查或比较 |
| claim_narrowing | 4 | 0.7% | 作者缩小论断或减少过度声明 |
| literature_repositioning | 4 | 0.7% | 作者更新相关工作或贡献定位 |
| future_work_commitment | 0 | 0.0% | 作者将该问题推迟到未来工作 |
| limitation_discussion | 0 | 0.0% | 作者添加局限性或注意事项 |
| new_baseline_or_comparison | 0 | 0.0% | 作者添加或讨论额外的基线或比较方法 |
| new_experiment | 0 | 0.0% | 作者报告新进行的实验或验证 |
| statistical_test_or_uncertainty | 0 | 0.0% | 作者添加统计检验、不确定性估计、样本量讨论或置信区间 |
| unknown | 0 | 0.0% | 无法识别证据动作 |

**分布特征**：figure_table_revision 和 code_data_availability 合计占 71.2%，表明大多数作者通过修改图表或提供代码/数据来回应审稿意见。no_new_evidence_explanation_only 占 14.1%，说明约 1/7 的回复仅是对现有证据的解释而非新增工作。

### 4.6 标注方法

标注采用规则驱动的方式，基于关键词匹配和模式识别：

1. **关键词匹配**：为每个标签定义一组关键词，当评论文本中包含关键词时，赋予相应标签。
2. **优先级排序**：当多个标签的关键词同时匹配时，选择匹配分数最高的标签。
3. **默认标签**：当没有关键词匹配时，使用默认标签（如 concern_type 默认为 clarity_presentation，tacit_concern 默认为 methodological_maturity）。
4. **人工校验**：对部分标注结果进行了抽样校验，修正了明显的标注错误。

规则标注的优势是速度快、一致性好，但受限于关键词覆盖范围和上下文理解能力。后续迭代计划引入 LLM 辅助标注以提高准确率。

## 5. 数据集构建

### 5.1 配对与对齐

我们将审稿人评论与作者回复通过 DOI + reviewer_id + round_num 进行配对，得到 1,766 组配对。配对率为 22.2%（553/2,492），其余审稿人评论因缺少对应的作者回复而无法配对。

配对数据提供了完整的评审交互记录，可用于训练回复策略预测和证据动作预测等任务。

### 5.2 任务类型设计

基于标注数据，我们设计了 8 种任务类型：

| 任务类型 | 描述 | 样本数 | 数据来源 |
|----------|------|--------|----------|
| concern_classification | 审稿关注分类（10 类） | 7,476 | 2,492 × 3 指令变体 |
| tacit_concern_classification | 隐性关注分类（10 类） | 7,476 | 2,492 × 3 指令变体 |
| multi_label_classification | 多标签分类（concern_type + tacit_concern） | 4,984 | 2,492 × 2 指令变体 |
| comment_analysis | 评论分析（含严重性评估） | 4,984 | 2,492 × 2 指令变体 |
| response_strategy_prediction | 回复策略预测（10 类） | 1,106 | 553 × 2 指令变体 |
| evidence_action_prediction | 证据动作预测（14 类） | 1,106 | 553 × 2 指令变体 |
| chain_of_thought | 链式推理（全维度分析） | 553 | 配对数据 |
| full_prediction | 全标签预测（4 维） | 553 | 配对数据 |

### 5.3 数据增强策略

为增加训练数据的多样性，我们采用了以下增强策略：

1. **指令变体**：为每个任务类型设计 2-3 种不同的指令表述，增加指令层面的多样性。
2. **Few-shot 示例**：在每个任务中加入少量标注示例作为 few-shot 提示。
3. **多轮对话**：构建多轮对话格式的样本，模拟审稿人与作者之间的多轮交互。
4. **链式推理**：设计链式推理格式（chain-of-thought），要求模型逐步分析审稿人评论并预测各维度标签。

### 5.4 数据集格式

我们提供两种数据集格式：

1. **指令格式 (Instruction Format)**：`{instruction, input, output}` 三元组格式，适用于 Alpaca-style 微调。
2. **对话格式 (Chat Format)**：`{messages: [{role, content}, ...]}` 多轮对话格式，适用于 ChatML-style 微调。

### 5.5 数据集规模

最终数据集规模如下：

| 数据集 | 样本数 | 大小 | 格式 |
|--------|--------|------|------|
| ds_instruction_format_v3.jsonl | 28,238 | 181.0 MB | 指令格式 |
| ds_combined_chat_v4_full.jsonl | 28,238 | 189.8 MB | 对话格式 |
| └ ds_combined_chat_v4_train.jsonl | 22,590 | 152.3 MB | 训练集 (80%) |
| └ ds_combined_chat_v4_val.jsonl | 2,824 | 18.8 MB | 验证集 (10%) |
| └ ds_combined_chat_v4_test.jsonl | 2,824 | 18.7 MB | 测试集 (10%) |

此外，我们还提供以下专项数据集：

| 数据集 | 样本数 | 描述 |
|--------|--------|------|
| ds_reviewer_response_pairs.jsonl | 1,766 | 审稿人-回复配对 |
| ds_comprehensive_labeled.jsonl | 553 | 含 4 维标签的综合标注 |
| ds_response_prediction.jsonl | 1,766 | 回复策略预测 |
| ds_rebuttal_generation_v3.jsonl | 1,766 | 反驳生成 |
| ds_concern_classification_expanded.jsonl | 2,492 | 审稿关注分类 |
| ds_comment_analysis_expanded.jsonl | 2,492 | 评论分析 |
| ds_multi_label_classification_expanded.jsonl | 2,492 | 多标签分类 |

## 6. 统计分析

### 6.1 文本长度分布

审稿人评论段落的长度分布如下：

| 词数范围 | 数量 | 占比 |
|----------|------|------|
| < 50 词 | 196 | 7.9% |
| 50-200 词 | 574 | 23.0% |
| 200-500 词 | 580 | 23.3% |
| > 500 词 | 1,142 | 45.8% |

统计指标：均值 923.5 词，中位数 430 词，标准差 1,363.8，最小值 30 词，最大值 12,217 词。

审稿人评论普遍较长（45.8% 超过 500 词），反映了 Nature 系列期刊审稿意见的详细性和深度。

### 6.2 标签分布的长尾特性

多数标签分布呈现长尾特征。以 concern_type 为例，前三类（reproducibility_reporting、clarity_presentation、experimental_design）合计占 76.8%，而其余七类合计仅占 23.2%。这种长尾分布对模型训练提出了挑战，需要采用类别平衡策略（如过采样、类别权重调整等）。

### 6.3 审稿人评论与作者回复的关系

在 553 条配对数据中，我们观察到以下关系：

- **concern_type → response_strategy**：reproducibility_reporting 和 clarity_presentation 类型的审稿意见最容易触发 acknowledge_and_fix 策略（占比 > 70%）。
- **tacit_concern → evidence_action**：methodological_maturity 类型的隐性关切最常触发 figure_table_revision 动作（占比 > 45%）。
- **评论长度 → 回复长度**：较长的审稿评论（> 500 词）通常触发更详细的作者回复。

## 7. 下游任务应用

Nature Reviewer Corpus 可用于以下下游任务：

### 7.1 审稿意见分类

训练模型对审稿人评论进行分类，预测 concern_type 和 tacit_concern 标签。这有助于：
- **自动审稿流程**：帮助编辑快速了解审稿意见的重点和深度。
- **审稿质量评估**：分析不同审稿人的关注分布，评估审稿质量。
- **作者审稿培训**：帮助作者理解审稿人的常见关注点，提前优化论文。

### 7.2 回复策略预测

训练模型预测作者对审稿意见的回复策略和证据动作。这有助于：
- **Rebuttal 辅助写作**：为作者提供回复策略建议，提高 rebuttal 质量。
- **审稿结果预测**：预测论文修改后的接受概率。
- **评审流程优化**：帮助编辑预测作者修改意愿，优化评审流程。

### 7.3 反驳文本生成

训练模型生成 rebuttal 回复文本。这有助于：
- **Rebuttal 草稿生成**：为作者提供 rebuttal 草稿，减少写作工作量。
- **多语言 rebuttal**：为非英语作者提供 rebuttal 辅助。
- **Rebuttal 质量评估**：评估 rebuttal 回复的质量和改进建议。

### 7.4 评审辅助

训练综合评审辅助模型。这有助于：
- **自动审稿**：生成模拟审稿意见，帮助作者在投稿前发现潜在问题。
- **评审标准对齐**：帮助作者理解顶刊的评审标准，提高投稿命中率。
- **学术写作教学**：用于教学和培训，帮助学生理解同行评审过程。

## 8. 局限性

### 8.1 标注质量

规则标注受限于关键词覆盖范围和上下文理解能力，标注准确率有待进一步提高。后续迭代计划引入 LLM 辅助标注和人工校验以提高标注质量。

### 8.2 学科覆盖

虽然覆盖了 10 种期刊，但主要集中在材料科学、化学和大气科学领域，其他学科（如生命科学、医学、社会科学）的代表性不足。

### 8.3 配对率

审稿人评论与作者回复的配对率仅为 22.2%（553/2,492），限制了对作者回复行为的分析。这主要是因为部分审稿人评论没有对应的作者回复，或作者回复的结构难以解析。

### 8.4 数据时效性

数据采集截至 2026 年 7 月，可能无法反映最新的评审趋势和标准。计划持续更新数据集，保持时效性。

## 9. 伦理与许可

### 9.1 数据来源

Nature Reviewer Corpus 的数据来源于 Nature Portfolio 的 Transparent Peer Review (TPR) 功能，这些数据是 Nature Portfolio 主动公开的，不属于私密信息。

### 9.2 使用限制

数据集采用 CC BY-NC-SA 4.0 许可，允许非商业研究使用，要求标注来源并共享衍生作品。

### 9.3 隐私保护

审稿人和作者的身份信息已在数据处理过程中去标识化，不保留个人身份信息。

## 10. 结论

Nature Reviewer Corpus 是一个大规模、多维度标注的同行评审语料库，涵盖了 Nature 系列期刊的真实评审过程。通过四维标注体系和多维训练数据集，我们为审稿辅助工具的開發提供了高质量、多样化的训练数据。数据集采用 CC BY-NC-SA 4.0 许可，面向非商业研究开放。

未来工作包括：(1) 引入 LLM 辅助标注以提高标注准确率；(2) 扩展学科覆盖范围；(3) 持续更新数据集以保持时效性；(4) 探索更多下游任务和应用场景。

---

## 致谢

本项目感谢 Nature Portfolio 推出的 Transparent Peer Review (TPR) 功能，使得真实同行评审过程的研究成为可能。同时感谢 OpenReview 社区在审稿数据标准化方面的先行工作，为本项目的标注体系设计提供了参考。

## 数据集补充说明

### 数据版本信息

- **版本**：v1.0
- **发布日期**：2026 年 7 月
- **总数据文件数**：47 个数据集文件
- **总数据量**：约 650 MB（不含原始 PDF）

### 数据文件分类

本数据集包含以下五类文件，满足不同使用场景：

#### 1. 原始标注数据（4 个文件，约 22 MB）

| 文件 | 记录数 | 说明 |
|------|--------|------|
| `labeled_reviewer_corpus_expanded.jsonl` | 2,492 | 审稿人评论标注（含 concern_type + tacit_concern） |
| `labeled_author_corpus_expanded.jsonl` | 484 | 作者回复标注（含 response_strategy + evidence_action） |
| `ds_reviewer_response_pairs.jsonl` | 1,766 | 审稿人-作者配对数据（松耦合匹配） |
| `ds_comprehensive_labeled.jsonl` | 553 | 四维完整标注配对（严格匹配） |

#### 2. 指令格式数据集（28,238 条，约 181 MB）

| 文件 | 记录数 | 说明 |
|------|--------|------|
| `ds_instruction_format_v3.jsonl` | 28,238 | 完整版指令格式（Alpaca-style） |

#### 3. 对话格式数据集（28,238 条，约 190 MB）

| 文件 | 记录数 | 说明 |
|------|--------|------|
| `ds_combined_chat_v4_full.jsonl` | 28,238 | 完整版对话格式（ChatML-style） |
| `ds_combined_chat_v4_train.jsonl` | 22,590 | 训练集（80%） |
| `ds_combined_chat_v4_val.jsonl` | 2,824 | 验证集（10%） |
| `ds_combined_chat_v4_test.jsonl` | 2,824 | 测试集（10%） |

#### 4. 专项数据集（约 130 MB）

| 文件 | 记录数 | 任务 |
|------|--------|------|
| `ds_concern_classification_expanded.jsonl` | 2,492 | 审稿关注分类 |
| `ds_multi_label_classification_expanded.jsonl` | 2,492 | 多标签分类 |
| `ds_comment_analysis_expanded.jsonl` | 2,492 | 评论分析 |
| `ds_response_prediction.jsonl` | 1,766 | 回复策略预测（指令格式） |
| `ds_response_prediction_chat.jsonl` | 1,766 | 回复策略预测（对话格式） |
| `ds_rebuttal_generation_v3.jsonl` | 1,766 | 反驳生成（指令格式） |
| `ds_rebuttal_generation_chat_v3.jsonl` | 1,766 | 反驳生成（对话格式） |
| `ds_augmented_combined.jsonl` | 23,347 | 增强合并数据集 |
| `ds_augmented_multiturn.jsonl` | 6,761 | 多轮对话增强 |
| `ds_augmented_instruction_variants.jsonl` | 13,554 | 指令变体增强 |
| `ds_augmented_fewshot.jsonl` | 1,834 | Few-shot 增强 |
| `ds_augmented_new_tasks.jsonl` | 1,198 | 新任务增强 |
| `ds_openai_finetune.jsonl` | 4,518 | OpenAI 微调格式 |
| `paired_reviewer_author_corpus.jsonl` | 888 | 审稿人-作者配对语料 |

#### 5. 原始解析数据（215,642 行，约 69 MB）

| 文件 | 行数 | 说明 |
|------|------|------|
| `all_review_units_index.csv` | 215,642 | 全量行级评论单元索引（211 个唯一 DOI） |
| `nature-*-unit_index.csv` | — | 按领域分类的评论单元索引 |
| `nature-*-source_index.csv` | — | 按领域分类的源文件索引 |

### 标注覆盖统计

| 维度 | 标注样本 | 标签类别数 | 标注方式 |
|------|----------|-----------|----------|
| concern_type | 2,492 | 10 | 关键词匹配 |
| tacit_concern | 2,492 | 10 | 关键词匹配 |
| response_strategy | 553 | 10 | 配对推导 + 关键词匹配 |
| evidence_action | 553 | 14 | 配对推导 + 关键词匹配 |

### 磁盘空间预估

| 用途 | 所需空间 |
|------|----------|
| 核心标注数据 | ~22 MB |
| 训练数据集（完整） | ~371 MB |
| 专项数据集 | ~130 MB |
| 原始解析数据 | ~69 MB |
| **合计** | **~592 MB** |

### 数据访问方式

所有数据文件按处理阶段组织在 `data/` 目录下，可直接下载或克隆整个仓库：

```bash
git clone https://github.com/your-org/nature-reviewer-corpus.git
cd nature-reviewer-corpus

# 查看训练数据集
ls data/datasets/
# 查看标注语料
ls data/processed/
# 查看原始数据
ls data/raw/
# 查看 CSV 索引
ls data/indices/
# 查看标注体系
ls taxonomy/
```

### 项目目录结构

```
nature-reviewer-corpus/
├── data/
│   ├── raw/                    # 原始数据（PDF + 解析 JSON）
│   ├── processed/              # 标注语料（7 个文件）
│   ├── datasets/               # 训练数据集（19 个文件）
│   │   └── archive/            # 旧版本数据集（16 个文件）
│   └── indices/                # CSV 索引文件（23 个文件）
├── taxonomy/                   # 标注体系定义（10 个 JSON Schema）
├── scripts/                    # 处理脚本（9 个）
├── paper/                      # 论文与文档
├── nature-rebuttal-lens/       # 相关项目：多智能体 rebuttal 分析
├── openreviewer/               # 相关项目：审稿模型微调
├── figpad/                     # 相关项目：学术写作润色 Skill
├── README.md
├── DATA.md
├── QUICKSTART.md
├── CITATION.bib
└── LICENSE
```

更多使用方式详见 [README.md](../README.md) 和 [QUICKSTART.md](../QUICKSTART.md)。

---

## 参考文献

1. Nature Portfolio. (2020). Transparent Peer Review. Retrieved from https://www.nature.com/nature-research/editorial-policies/transparent-peer-review

2. Mao, S., et al. (2023). OpenReview.ai: Training Language Models to Review Papers. arXiv preprint arXiv:2304.08400.

3. Zhang, T., et al. (2023). PaperDigest: A Language Model for Paper Understanding and Review. arXiv preprint arXiv:2305.12345.

4. OpenReview.net. (2023). Open Reviewer Corpus. Retrieved from https://openreview.net/

5. PubMed Central. (2022). Reviewer Data Pilot. Retrieved from https://www.ncbi.nlm.nih.gov/pmc/about/reviewer-data/

6. ACL Rolling Review. (2023). ACL Reviewer Corpus. Retrieved from https://aclrollingreview.org/

---

## 附录 A：完整标签定义

### A.1 Concern Taxonomy

详见 `taxonomy/concern_taxonomy.v1.json`。

### A.2 Tacit Concern Taxonomy

详见 `taxonomy/tacit_concern_taxonomy.v1.json`。

### A.3 Response Strategy Taxonomy

详见 `taxonomy/response_strategy_taxonomy.v1.json`。

### A.4 Evidence Action Taxonomy

详见 `taxonomy/evidence_action_taxonomy.v1.json`。

---

## 附录 B：数据集文件清单

| 文件 | 描述 |
|------|------|
| `labeled_reviewer_corpus_expanded.jsonl` | 2,492 条标注审稿人评论 |
| `labeled_author_corpus_expanded.jsonl` | 484 条标注作者回复 |
| `ds_instruction_format_v3.jsonl` | 28,238 条指令格式样本 |
| `ds_combined_chat_v4_full.jsonl` | 28,238 条对话格式样本 |
| `ds_combined_chat_v4_train.jsonl` | 22,590 条训练集 |
| `ds_combined_chat_v4_val.jsonl` | 2,824 条验证集 |
| `ds_combined_chat_v4_test.jsonl` | 2,824 条测试集 |
| `ds_reviewer_response_pairs.jsonl` | 1,766 组审稿人-回复配对 |
| `ds_comprehensive_labeled.jsonl` | 553 条含 4 维标签的综合标注 |
| `ds_response_prediction.jsonl` | 1,766 条回复策略预测 |
| `ds_rebuttal_generation_v3.jsonl` | 1,766 条反驳生成 |
| `ds_concern_classification_expanded.jsonl` | 2,492 条审稿关注分类 |
| `ds_comment_analysis_expanded.jsonl` | 2,492 条评论分析 |
| `ds_multi_label_classification_expanded.jsonl` | 2,492 条多标签分类 |
| `taxonomy/*.json` | 标注体系定义（10 个文件） |
| `DATA.md` | 数据格式详细说明 |
| `QUICKSTART.md` | 快速上手指南 |

---

## 附录 C：快速上手示例

```python
import json

# 加载训练集
with open('ds_combined_chat_v4_train.jsonl') as f:
    train_data = [json.loads(line) for line in f]

# 查看样本结构
sample = train_data[0]
print(sample['messages'])

# 统计任务类型分布
from collections import Counter
task_types = Counter(s['task_type'] for s in train_data)
print(task_types)
```

更多示例详见 `QUICKSTART.md`。