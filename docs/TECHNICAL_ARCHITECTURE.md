# Proposed Technical Architecture: Temporal Transformer Framework for Corporate Sustainability Accountability

## 1. System Overview
Rather than relying on zero-shot LLM prompting, we propose a dedicated, modular **5-component evidence-grounded NLP pipeline** that tracks individual corporate ESG commitments longitudinally across reporting years (2015–2025).

## 2. Architecture Components (Self-Developed vs. Pretrained)

| Component | Purpose | Pretrained Backbone | Self-Developed / Fine-Tuned Logic |
| :--- | :--- | :--- | :--- |
| **1. Commitment Extractor** | Identify commitment sentences & extract structured fields (metric, baseline, deadline, scope) | `ClimateBERT` / `RoBERTa-large` | Fine-tuned sequence-labeling & structured JSON extraction head with document/page provenance |
| **2. Cross-Year Matcher** | Link the same commitment across consecutive annual reports despite rephrasing | `Sentence-BERT` (`all-mpnet-base-v2`) | Contrastive learning (SimCSE / triplet loss) on longitudinal commitment pairs |
| **3. Evidence Retriever** | Retrieve supporting text/table snippets in subsequent reports | `BGE-large` / `BM25` hybrid | Hybrid dense-sparse retriever over segmented PDF text & extracted tables |
| **4. Change & NLI Evaluator** | Classify evolution: *achieved, progressing, delayed, weakened, strengthened, missed, disappeared* + *abstain* | `Llama-3` / `Qwen-2.5` / `Mistral` (open-weight) | LoRA fine-tuning on annotated longitudinal pairs with abstention threshold |
| **5. Numerical Reasoner** | Compare target values, baseline years, deadlines & reported outcomes | Deterministic Python + Symbolic Parser | Custom unit normalization (MtCO2e, %, MWh) & timeline delta verification |

## 3. Validation Strategy (WP5)
- **Baselines:** Zero-shot & few-shot LLM prompting, TF-IDF + cosine matching, rule-based regex extraction.
- **Metrics:** Precision, Recall, Macro-F1 (7-class + abstention), cross-document matching accuracy, numerical reasoning accuracy, evidence retrieval Recall@k, hallucination rate, and ECE calibration.
- **Splits:** Strict **out-of-time** (train 2015–2021, test 2022–2025) and **unseen-company** validation.
