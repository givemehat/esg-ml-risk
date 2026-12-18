# WP1: Targeted Literature Review & Research Gap Analysis

**Research Topic:** *From ESG Promises to ESG Performance: A Temporal Transformer Framework for Corporate Sustainability Accountability*  
**Authors:** Rajnish Singh, Katyayani Jaiswal | **Academic Guide:** Prof. Valentina Lagasio (Sapienza University of Rome)

---

## 1. Core Literature Pillars

1. **Transformer-Based Analysis of Sustainability Reports:** Domain-adapted encoders (`FinBERT`, Araci 2019; `ClimateBERT`, Webersinke et al. 2021) outperform generic LLMs and lexical dictionaries on ESG terminology.
2. **ESG Commitment Extraction & Verification:** Identifying net-zero pledges, Scope 1/2/3 targets, and greenwashing discrepancies (Lagasio 2024, *IRFA*; Schimanski et al. 2024).
3. **Corporate Climate Target Accountability:** Empirical evidence showing that corporate emission targets frequently lack interim milestones, enforcement, or verifiable outcomes.
4. **Temporal Information Extraction & Cross-Document Event Matching:** Linking the same corporate pledge across multi-year filings despite rephrasing, structural reorganization, or baseline restatements.
5. **Natural Language Inference (NLI) & Contradiction Detection:** Classifying whether a subsequent disclosure entails, contradicts, weakens, or omits a prior commitment.
6. **Retrieval-Augmented Generation (RAG) for Corporate Disclosures:** Grounding every classification in exact document-level and page-level evidence to prevent LLM hallucinations.

---

## 2. Positioning Against Key Recent Studies

| Study | Venue & Year | Core Focus | Limitation / Gap | How Our Framework Differs |
| :--- | :--- | :--- | :--- | :--- |
| **Limited accountability and awareness of corporate emissions target outcomes** (`10.1038/s41558-024-02236-3`) | *Nature Climate Change*, 2025 | Empirical audit of whether companies meet or miss stated 2020/2025 emissions targets. | Relies on static, manually compiled target snapshots; lacks an automated longitudinal NLP pipeline. | We automate **year-by-year commitment tracking** directly from raw 2015–2025 PDFs with page-level provenance. |
| **The alignment of companies’ sustainability behavior and emissions with global climate targets** (`10.1038/s41467-023-43116-2`) | *Nature Communications*, 2023 | Evaluates alignment of corporate emissions trajectories with 1.5°C / 2°C global pathways. | Focuses on aggregate emissions alignment rather than tracking individual narrative promises and their textual evolution. | We track **individual commitments longitudinally** (achieved, progressing, delayed, weakened, strengthened, missed, disappeared). |
| **Assessing corporate sustainability with large language models: evidence from Europe** (`10.1038/s41467-026-75160-z`) | *Nature Communications*, 2026 | Uses LLMs to score corporate sustainability across European firms. | Treats each report as an independent cross-sectional snapshot; relies on prompting rather than dedicated longitudinal NLI. | We build a **dedicated 5-component NLP architecture** (contrastive cross-year matcher + LoRA NLI + numerical reasoner) with abstention. |
| **Judging It, Washing It: Scoring and Greenwashing Corporate Climate Disclosures using LLMs** | *ClimateNLP*, 2025 | LLM-based scoring and greenwashing detection in climate disclosures. | Focuses on single-period rhetoric/greenwashing scoring without reconstructing multi-year commitment trajectories. | We reconstruct **multi-year commitment evolution**, separating legitimate methodological revisions from ambition reductions. |
| **ESG-washing detection in corporate sustainability reports** (`10.1016/j.irfa.2024.103742`) | *IRFA*, 2024 (Lagasio) | Introduces ESG-washing Severity Index (ESGSI) comparing narrative tone vs. quantitative performance. | Cross-sectional discrepancy index; does not track individual target deadlines, baselines, or disappearance over time. | We extend ESGSI into a **longitudinal ESG Accountability Index** grounded in commitment fulfilment, delays, and disappearance. |
