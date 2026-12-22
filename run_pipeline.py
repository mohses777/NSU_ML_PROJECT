"""
NSU Machine Learning Final Project:
Classifying Medical Questions by Reasoning Type (GraphRAG-Bench Medical)

Follows the core principles from NSU_ML:
- Clean data hygiene (no label/evidence leakage, deduplication before splitting)
- Stratified train/test split and 5-fold stratified cross-validation
- Scikit-learn Pipelines (fit preprocessing only on training folds)
- Systematic comparison of course models:
  Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, k-NN, Linear & RBF SVM
- Dimensionality reduction (TruncatedSVD) for 2D visualization
- Hyperparameter tuning (GridSearchCV) and feature ablation
- Held-out test evaluation, confusion matrix, interpretability, and error analysis
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "medical_questions.json"
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"

DATASET_URL = (
    "https://raw.githubusercontent.com/GraphRAG-Bench/GraphRAG-Benchmark/"
    "fdbab5959b18c96532580877ffe27d112bccc0ec/Datasets/Questions/medical_questions.json"
)

CLASS_ORDER = [
    "Fact Retrieval",
    "Complex Reasoning",
    "Contextual Summarize",
    "Creative Generation",
]


class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract simple, leakage-free structural features from question text."""

    feature_names_ = [
        "word_count",
        "char_count",
        "avg_word_len",
        "sentence_count",
        "comma_count",
        "question_mark_count",
        "starts_with_wh",
        "has_roleplay_cue",
        "has_causal_cue",
        "has_summary_cue",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            t = str(text).strip()
            t_low = t.lower()
            words = re.findall(r"\b\w+\b", t_low)
            n_words = len(words)
            n_chars = len(t)
            avg_len = float(np.mean([len(w) for w in words])) if words else 0.0
            n_sents = max(1, len(re.findall(r"[.!?]+", t)))
            n_commas = t.count(",")
            n_qmarks = t.count("?")
            starts_wh = int(bool(re.match(r"^(what|which|who|when|where|how|why|is|are|can|do|does)\b", t_low)))
            roleplay_cue = int(
                bool(
                    re.search(
                        r"\b(imagine|assume|you are|role|write a|draft|letter|note|compose|narrative|story|email|script)\b",
                        t_low,
                    )
                )
            )
            causal_cue = int(
                bool(
                    re.search(
                        r"\b(why|if a patient|differ|compare|impact|influence|relationship|lead to|implications|how does)\b",
                        t_low,
                    )
                )
            )
            summary_cue = int(
                bool(
                    re.search(
                        r"\b(main|summarize|summary|overview|typical|key|overall|all the|range of|various)\b",
                        t_low,
                    )
                )
            )
            rows.append(
                [
                    n_words,
                    n_chars,
                    avg_len,
                    n_sents,
                    n_commas,
                    n_qmarks,
                    starts_wh,
                    roleplay_cue,
                    causal_cue,
                    summary_cue,
                ]
            )
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


def ensure_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset to {DATA_PATH} ...")
        urllib.request.urlretrieve(DATASET_URL, DATA_PATH)
    with open(DATA_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    df = pd.DataFrame(raw)
    return df


def build_feature_union(
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_features: int = 8000,
    include_structural: bool = True,
    include_tfidf: bool = True,
) -> FeatureUnion:
    transformers = []
    if include_tfidf:
        transformers.append(
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            )
        )
    if include_structural:
        transformers.append(
            (
                "struct",
                Pipeline(
                    [
                        ("extract", StructuralFeatureExtractor()),
                        ("scale", StandardScaler()),
                    ]
                ),
            )
        )
    return FeatureUnion(transformers)


def to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X


def plot_eda(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10})

    # 1. Class distribution
    counts = df["question_type"].value_counts().reindex(CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", alpha=0.88)
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 18,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Class Distribution of Medical Questions (n = 2,056 unique)")
    ax.set_ylabel("Number of Questions")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=160)
    plt.close()

    # 2. Word count distribution by reasoning type
    df = df.copy()
    df["word_count"] = df["question"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    grouped = [df.loc[df["question_type"] == c, "word_count"].values for c in CLASS_ORDER]
    bp = ax.boxplot(grouped, tick_labels=CLASS_ORDER, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Question Length (Word Count) by Reasoning Type")
    ax.set_ylabel("Word Count (outliers hidden)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "question_length_by_class.png", dpi=160)
    plt.close()


def plot_svd_projection(X_train: pd.Series, y_train: pd.Series) -> None:
    tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)
    X_vec = tfidf.fit_transform(X_train)
    svd = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)
    coords = svd.fit_transform(X_vec)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    colors = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5"]
    for cls, color in zip(CLASS_ORDER, colors):
        mask = (y_train == cls).values
        ax.scatter(coords[mask, 0], coords[mask, 1], label=cls, alpha=0.55, s=18, c=color)
    var_pct = svd.explained_variance_ratio_.sum() * 100
    ax.set_title(f"2D TruncatedSVD Projection of TF-IDF Features (Training Set, {var_pct:.1f}% var.)")
    ax.set_xlabel("SVD Component 1")
    ax.set_ylabel("SVD Component 2")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "svd_2d_projection.png", dpi=160)
    plt.close()


def plot_model_comparison(cv_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    df_sorted = cv_df.sort_values("cv_f1_macro_mean", ascending=True)
    y_pos = np.arange(len(df_sorted))
    ax.barh(
        y_pos,
        df_sorted["cv_f1_macro_mean"],
        xerr=df_sorted["cv_f1_macro_std"],
        color="#2b6cb0",
        alpha=0.85,
        capsize=4,
        edgecolor="black",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["model"])
    ax.set_xlabel("5-Fold Stratified CV Macro-F1 (mean ± std)")
    ax.set_title("Model Comparison on Training Set (5-Fold Stratified CV)")
    ax.set_xlim(0, 1.0)
    for i, (m, s) in enumerate(zip(df_sorted["cv_f1_macro_mean"], df_sorted["cv_f1_macro_std"])):
        ax.text(m + s + 0.015, i, f"{m:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_cv.png", dpi=160)
    plt.close()


def plot_confusion_matrices(y_true, y_pred, model_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    short_labels = ["Fact\nRetrieval", "Complex\nReasoning", "Contextual\nSummarize", "Creative\nGeneration"]

    cm_raw = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    ConfusionMatrixDisplay(cm_raw, display_labels=short_labels).plot(
        ax=axes[0], cmap="Blues", colorbar=False, values_format="d"
    )
    axes[0].set_title(f"{model_name} — Counts (Test Set)")

    cm_norm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER, normalize="true")
    ConfusionMatrixDisplay(cm_norm, display_labels=short_labels).plot(
        ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f"
    )
    axes[1].set_title(f"{model_name} — Row-Normalized Recall")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_test.png", dpi=160)
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & clean data
    raw_df = ensure_dataset()
    n_raw = len(raw_df)
    n_missing = int(raw_df[["question", "question_type"]].isna().sum().sum())

    # Keep ONLY question text and target label (no answer/evidence leakage!)
    df = raw_df[["id", "question", "question_type"]].copy()
    df["question"] = df["question"].str.strip()
    df = df.drop_duplicates(subset=["question"], keep="first").reset_index(drop=True)
    n_clean = len(df)
    n_dups = n_raw - n_clean

    print(f"Loaded {n_raw} rows -> removed {n_dups} duplicate questions -> {n_clean} unique questions (missing: {n_missing}).")

    # 2. EDA plots & stats
    plot_eda(df)
    eda_stats = {}
    df["word_count"] = df["question"].str.split().str.len()
    for cls in CLASS_ORDER:
        sub = df[df["question_type"] == cls]
        eda_stats[cls] = {
            "count": int(len(sub)),
            "pct": round(len(sub) / len(df) * 100, 2),
            "median_words": float(sub["word_count"].median()),
            "mean_words": round(float(sub["word_count"].mean()), 1),
        }

    # 3. Stratified 80/20 Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["question"],
        df["question_type"],
        test_size=0.20,
        stratify=df["question_type"],
        random_state=RANDOM_STATE,
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # 4. Dimensionality Reduction visualization (train only)
    plot_svd_projection(X_train, y_train)

    # 5. Model Comparison (5-Fold Stratified CV on Train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    base_features = build_feature_union()

    models = {
        "Dummy (Most Frequent)": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline(
            [
                ("features", base_features),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Linear SVM (LinearSVC)": Pipeline(
            [
                ("features", base_features),
                ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000)),
            ]
        ),
        "RBF SVM (SVC)": Pipeline(
            [
                ("features", base_features),
                ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree (depth=12)": Pipeline(
            [
                ("features", base_features),
                ("clf", DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("features", base_features),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (SVD+GB)": Pipeline(
            [
                ("features", base_features),
                ("svd", TruncatedSVD(n_components=100, random_state=RANDOM_STATE)),
                ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=RANDOM_STATE)),
            ]
        ),
        "k-NN (k=7, cosine)": Pipeline(
            [
                ("features", base_features),
                ("clf", KNeighborsClassifier(n_neighbors=7, metric="cosine", weights="distance")),
            ]
        ),
    }

    cv_rows = []
    for name, pipe in models.items():
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1_macro", "accuracy"],
            n_jobs=-1,
        )
        row = {
            "model": name,
            "cv_f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 4),
            "cv_f1_macro_std": round(float(scores["test_f1_macro"].std()), 4),
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
        }
        cv_rows.append(row)
        print(
            f"  {name:28s} | Macro-F1: {row['cv_f1_macro_mean']:.4f} ± {row['cv_f1_macro_std']:.4f}"
            f" | Acc: {row['cv_accuracy_mean']:.4f}"
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)
    plot_model_comparison(cv_df)

    # 6. Feature Ablation (using Logistic Regression as clean probe)
    ablation_rows = []
    for label, use_tfidf, use_struct in [
        ("Structural features only (10 features)", False, True),
        ("TF-IDF only (word 1-2 grams)", True, False),
        ("TF-IDF + Structural features", True, True),
    ]:
        pipe = Pipeline(
            [
                ("features", build_feature_union(include_tfidf=use_tfidf, include_structural=use_struct)),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        )
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["f1_macro", "accuracy"], n_jobs=-1)
        ablation_rows.append(
            {
                "feature_set": label,
                "cv_f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 4),
                "cv_f1_macro_std": round(float(scores["test_f1_macro"].std()), 4),
                "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            }
        )
    print("\nFeature Ablation (Logistic Regression, 5-fold CV):")
    for r in ablation_rows:
        print(f"  {r['feature_set']:40s} | Macro-F1: {r['cv_f1_macro_mean']:.4f} | Acc: {r['cv_accuracy_mean']:.4f}")

    # 7. Hyperparameter Tuning (GridSearchCV on top 2 linear models)
    tuning_results = {}

    lr_pipe = Pipeline(
        [
            ("features", build_feature_union()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    lr_grid = GridSearchCV(
        lr_pipe,
        param_grid={
            "features__tfidf__ngram_range": [(1, 1), (1, 2)],
            "features__tfidf__min_df": [1, 2],
            "clf__C": [0.3, 1.0, 3.0, 10.0],
            "clf__class_weight": [None, "balanced"],
        },
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    tuning_results["Logistic Regression"] = {
        "best_cv_f1_macro": round(float(lr_grid.best_score_), 4),
        "best_params": lr_grid.best_params_,
    }

    svm_pipe = Pipeline(
        [
            ("features", build_feature_union()),
            ("clf", LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),
        ]
    )
    svm_grid = GridSearchCV(
        svm_pipe,
        param_grid={
            "features__tfidf__ngram_range": [(1, 1), (1, 2)],
            "features__tfidf__min_df": [1, 2],
            "clf__C": [0.1, 0.3, 1.0, 3.0],
            "clf__class_weight": [None, "balanced"],
        },
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    svm_grid.fit(X_train, y_train)
    tuning_results["Linear SVM"] = {
        "best_cv_f1_macro": round(float(svm_grid.best_score_), 4),
        "best_params": svm_grid.best_params_,
    }

    print("\nHyperparameter Tuning (5-fold CV Macro-F1):")
    for m_name, res in tuning_results.items():
        print(f"  {m_name:22s} | Best CV Macro-F1: {res['best_cv_f1_macro']:.4f} | Params: {res['best_params']}")

    # Select winner strictly by CV score
    if lr_grid.best_score_ >= svm_grid.best_score_:
        best_name = "Tuned Logistic Regression"
        best_model = lr_grid.best_estimator_
    else:
        best_name = "Tuned Linear SVM"
        best_model = svm_grid.best_estimator_

    # 8. Final Held-Out Test Evaluation (evaluated ONCE)
    y_pred = best_model.predict(X_test)
    test_acc = round(float(accuracy_score(y_test, y_pred)), 4)
    test_f1_macro = round(float(f1_score(y_test, y_pred, average="macro")), 4)
    test_f1_weighted = round(float(f1_score(y_test, y_pred, average="weighted")), 4)
    report_dict = classification_report(y_test, y_pred, labels=CLASS_ORDER, output_dict=True)
    report_text = classification_report(y_test, y_pred, labels=CLASS_ORDER, digits=4)

    print(f"\n=== Final Model on Held-Out Test Set: {best_name} ===")
    print(f"Test Accuracy: {test_acc:.4f} | Test Macro-F1: {test_f1_macro:.4f} | Weighted-F1: {test_f1_weighted:.4f}")
    print(report_text)

    plot_confusion_matrices(y_test, y_pred, best_name)

    # 9. Interpretability: Top predictive features per class
    feature_union = best_model.named_steps["features"]
    tfidf_names = feature_union.transformer_list[0][1].get_feature_names_out()
    struct_names = np.array([f"[struct] {n}" for n in StructuralFeatureExtractor.feature_names_])
    all_feature_names = np.concatenate([tfidf_names, struct_names])

    clf = best_model.named_steps["clf"]
    top_features = {}
    for idx, cls in enumerate(clf.classes_):
        coefs = clf.coef_[idx]
        top_idx = np.argsort(coefs)[-10:][::-1]
        top_features[cls] = [(str(all_feature_names[i]), round(float(coefs[i]), 3)) for i in top_idx]

    # 10. Error Analysis: collect sample misclassifications
    test_df = pd.DataFrame({"question": X_test.values, "true": y_test.values, "pred": y_pred})
    errors_df = test_df[test_df["true"] != test_df["pred"]].copy()
    error_pairs = (
        errors_df.groupby(["true", "pred"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    sample_errors = errors_df.head(12).to_dict(orient="records")

    print(f"Total test errors: {len(errors_df)} / {len(test_df)}")
    print("Most frequent confusion pairs:")
    for _, row in error_pairs.head(6).iterrows():
        print(f"  {row['true']} -> {row['pred']}: {row['count']}")

    # Save all results to JSON for report & notebook verification
    summary = {
        "dataset": {
            "source": "GraphRAG-Bench Medical (commit fdbab5959b18c96532580877ffe27d112bccc0ec)",
            "raw_rows": n_raw,
            "duplicates_removed": n_dups,
            "unique_questions": n_clean,
            "missing_values": n_missing,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "class_stats": eda_stats,
        },
        "cv_comparison": cv_df.to_dict(orient="records"),
        "feature_ablation": ablation_rows,
        "hyperparameter_tuning": tuning_results,
        "final_model": {
            "name": best_name,
            "test_accuracy": test_acc,
            "test_f1_macro": test_f1_macro,
            "test_f1_weighted": test_f1_weighted,
            "classification_report": report_dict,
            "confusion_matrix_labels": CLASS_ORDER,
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=CLASS_ORDER).tolist(),
            "top_features_per_class": top_features,
            "total_test_errors": int(len(errors_df)),
            "top_confusion_pairs": error_pairs.head(8).to_dict(orient="records"),
            "sample_errors": sample_errors,
        },
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics to {RESULTS_DIR / 'metrics.json'} and plots to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
