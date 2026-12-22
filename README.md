# Classifying Medical Questions by Reasoning Type

**NSU Machine Learning — Final Project**

A lightweight, reproducible classical machine learning pipeline (following the `NSU_ML` course principles) that classifies medical questions from **GraphRAG-Bench** into four reasoning types (`Fact Retrieval`, `Complex Reasoning`, `Contextual Summarize`, `Creative Generation`) to support query routing in [Verifiable-Semantic-RAG](https://github.com/mohses777/Verifiable-Semantic-RAG).

## Project Structure

```text
.
├── medical_question_classification.ipynb   # Main walkthrough notebook (EDA, CV, tuning, error analysis)
├── run_pipeline.py                         # Reproducible end-to-end script (saves metrics & figures)
├── requirements.txt                        # Core NSU_ML dependencies (numpy, pandas, scikit-learn, matplotlib)
├── figures/                                # Generated plots (EDA, 2D SVD, CV comparison, confusion matrix)
├── results/metrics.json                    # Saved evaluation metrics and error analysis
└── data/                                   # Git-ignored; auto-downloaded from GraphRAG-Bench on first run
```

## Quick Start

```powershell
pip install -r requirements.txt
python run_pipeline.py
```

Or open `medical_question_classification.ipynb` in Jupyter Notebook / VS Code and run all cells.

## Headline Results (Held-Out Test Set, n = 412)

- **Selected Model:** Tuned Logistic Regression (`TF-IDF 1–2 grams` + 10 scaled structural features, `C=3.0`, `class_weight="balanced"`)
- **Test Accuracy:** `90.78%`
- **Test Macro-F1:** `0.8866` (5-fold CV Macro-F1: `0.8896`, vs. Dummy baseline `0.1734`)
- **Per-Class F1:** `Creative Generation` `0.985`, `Fact Retrieval` `0.966`, `Complex Reasoning` `0.854`, `Contextual Summarize` `0.741`

## Dataset Note

`data/medical_questions.json` is fetched from `GraphRAG-Bench/GraphRAG-Benchmark` (commit `fdbab5959b18c96532580877ffe27d112bccc0ec`, 2,062 raw records → 2,056 unique questions after deduplication). Following `Verifiable-Semantic-RAG`, `data/` is listed in `.gitignore` because the upstream NCCN-derived benchmark text has an unresolved redistribution license.
