"""Build descriptive EDA and saved-CV figures for the DA06 presentation.

Read the existing CSVs and metadata only: no fitting, tuning, model loading, or
test-based selection. Run from any working directory with Python 3.12:
    py -3.12 -X utf8 Code/build_presentation_figures.py
Outputs use the same RUNTIME/Figures and RUNTIME/Results layout as the project.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_core import CATEGORY_MAP, CLASS_NAMES, RUNTIME


MODEL_NAMES = [
    "Gaussian Naive Bayes", "Logistic Regression", "K-Nearest Neighbors", "Decision Tree",
    "Support Vector Machine", "Bagging (Decision Tree)", "Random Forest", "AdaBoost",
    "Gradient Boosting", "Soft Voting (LR+SVM+RF)",
]
SHORT_NAMES = ["Gaussian NB", "Logistic Regression", "KNN", "Decision Tree", "SVM", "Bagging", "Random Forest",
               "AdaBoost", "Gradient Boosting", "Soft Voting"]
EDA_FEATURES = ["Age", "ALB", "ALT", "AST", "GGT", "BIL"]
DPI = 180


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    """Raise explicitly, so integrity checks also run under python -O."""
    if not condition:
        raise ValueError(message)


def read_inputs():
    paths = [
        "Data/HepatitisCdata.csv", "Models/model_metadata.json",
        "Results/binary_cv_comparison.csv", "Results/multiclass_cv_comparison.csv",
        "Results/split_indices.json",
    ]
    payloads = {name: (RUNTIME / name).read_bytes() for name in paths}
    metadata = json.loads(payloads["Models/model_metadata.json"].decode("utf-8"))
    require(sha256(payloads[paths[0]]) == metadata["dataset_sha256"],
            "Dataset checksum differs from the saved model metadata; rebuild the study coherently first.")
    raw = pd.read_csv(io.BytesIO(payloads[paths[0]]))
    require(list(raw.shape) == metadata["raw_dataset_shape"], "Dataset shape differs from metadata.")
    require(raw.Category.value_counts().to_dict() == metadata["class_distribution"],
            "Class counts differ from metadata.")
    require(raw.isna().sum().to_dict() == metadata["missing_values"], "Missing counts differ from metadata.")
    require(raw.Category.isin(CATEGORY_MAP).all(), "Unrecognized Category label.")
    comparisons = {}
    for task, metric, best_key in [
        ("binary", "f2", "best_binary_model"),
        ("multiclass", "macro_f1", "best_multiclass_model"),
    ]:
        filename = f"Results/{task}_cv_comparison.csv"
        frame = pd.read_csv(io.BytesIO(payloads[filename]))
        reference = metadata[f"{task}_cv_comparison"]
        require(frame.model.tolist() == MODEL_NAMES, f"Unexpected ten-model order in {filename}.")
        require([row["model"] for row in reference] == MODEL_NAMES, "Metadata model order differs.")
        require(set(frame.columns) == set(reference[0]), f"Column schema differs in {filename}.")
        # Check all saved scores, standard deviations, and parameters, not just
        # the three quantities drawn. CSV floating-point round trips use a
        # small tolerance; full precision is retained in the source tables.
        for row, expected in zip(frame.to_dict("records"), reference):
            for column, value in row.items():
                if column == "model":
                    require(value == expected[column], "Model name differs from metadata.")
                elif column == "parameters":
                    require(ast.literal_eval(value) == expected[column],
                            f"Parameter mismatch for {task}/{row['model']}.")
                elif expected[column] is None:
                    require(pd.isna(value), f"Expected an empty cell for {task}/{row['model']}/{column}.")
                else:
                    if column.startswith(("nested_", "flat_", "p_vs_")):
                        require(math.isfinite(float(value)) and 0 <= float(value) <= 1,
                                f"Invalid score/std/p in {task}/{row['model']}/{column}.")
                    require(math.isclose(float(value), float(expected[column]), rel_tol=1e-12, abs_tol=1e-14),
                            f"Value mismatch for {task}/{row['model']}/{column}.")
        # This only confirms the already-recorded selection against its stated
        # train-CV criterion. It never changes or fits the selected model.
        require(frame.loc[frame[f"nested_{metric}"].idxmax(), "model"] == metadata[best_key],
                f"Recorded {task} selection does not match its saved nested-CV criterion.")
        comparisons[task] = frame
    return raw, metadata, comparisons, payloads


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CCD4DD")
    ax.tick_params(colors="#384657", labelsize=10)
    ax.set_axisbelow(True)


def histograms(raw: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.8))
    fig.subplots_adjust(left=.07, right=.98, top=.85, bottom=.21, hspace=.55, wspace=.28)
    fig.suptitle("Observed feature distributions", x=.07, y=.97, ha="left", fontsize=21, weight="bold")
    fig.text(.07, .91, "Full dataset | Original recorded scale | Outliers retained", fontsize=12, color="#536479")
    stats = {}
    for ax, feature in zip(axes.flat, EDA_FEATURES):
        values = pd.to_numeric(raw[feature], errors="raise").dropna()
        require(np.isfinite(values).all(), f"Non-finite observed {feature} values.")
        counts, edges, _ = ax.hist(values, bins=25, color="#336D98", edgecolor="white", linewidth=.7)
        ax.set_title(feature, loc="left", fontsize=13, weight="bold")
        ax.text(1, 1.04, f"n={len(values)} | missing={len(raw)-len(values)}", transform=ax.transAxes,
                ha="right", fontsize=9, color="#536479")
        ax.set_xlabel("Recorded value", fontsize=10)
        ax.set_ylabel("Record count", fontsize=10)
        ax.grid(axis="y", alpha=.18)
        style_axis(ax)
        stats[feature] = {
            "n_observed": len(values), "n_missing": len(raw)-len(values),
            "bin_edges": edges.tolist(), "bin_counts": counts.astype(int).tolist(),
            "min": float(values.min()), "max": float(values.max()),
        }
    fig.text(.07, .065,
             f"Source: Data/HepatitisCdata.csv | {len(raw)} records; descriptive EDA on the full dataset.\n"
             "Each panel omits only that feature's missing values. No imputation, trimming, or model fitting.",
             fontsize=10, color="#536479", linespacing=1.6)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return stats


def scatter_alt_ast(raw: pd.DataFrame, metadata: dict, path: Path):
    observed = raw.dropna(subset=["ALT", "AST"])
    correlation = float(observed[["ALT", "AST"]].corr().loc["ALT", "AST"])
    require(math.isclose(correlation, metadata["alt_ast_pearson"], abs_tol=1e-12),
            "ALT/AST correlation differs from the saved descriptive statistic.")
    fig, ax = plt.subplots(figsize=(12.8, 7.6))
    fig.subplots_adjust(left=.085, right=.70, top=.82, bottom=.17)
    fig.suptitle("ALT and AST across the recorded categories", x=.085, y=.97,
                 ha="left", fontsize=20, weight="bold")
    fig.text(.085, .90, f"Pairwise observed values | Pearson r = {correlation:.4f}",
             fontsize=12, color="#536479")
    colors = ["#8194A5", "#B87600", "#007FA3", "#8B63A4", "#D44D45"]
    markers = ["o", "D", "^", "s", "P"]
    group_counts = {}
    for category, index in CATEGORY_MAP.items():
        group = observed[observed.Category == category]
        group_counts[category] = len(group)
        ax.scatter(group.ALT, group.AST, label=f"{CLASS_NAMES[index]} (n={len(group)})",
                   color=colors[index], marker=markers[index], s=28 if index == 0 else 58,
                   alpha=.40 if index == 0 else .90,
                   edgecolors="white", linewidths=.45, zorder=index+2)
    ax.set_xlabel("ALT (recorded value)", fontsize=12)
    ax.set_ylabel("AST (recorded value)", fontsize=12)
    ax.grid(alpha=.16)
    style_axis(ax)
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.025, 1.015), frameon=False,
                       title="Recorded Category", fontsize=11, title_fontsize=12, labelspacing=1.2)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.text(.735, .47, f"Plotted: {len(observed)} / {len(raw)} records\nMissing ALT or AST: {len(raw)-len(observed)}\n\n"
             "Five labels are recorded groups;\nthey are not an ordered scale.\n\n"
             "Correlation describes association;\nit does not establish causation.",
             fontsize=10.5, color="#536479", linespacing=1.6, va="top")
    fig.text(.085, .065,
             "Source: Data/HepatitisCdata.csv | Descriptive EDA on the full dataset.\n"
             "Pairwise complete rows only; raw axes and outliers retained. No model fitting.",
             fontsize=10, color="#536479", linespacing=1.6)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return {"n_complete_pairs": len(observed), "n_omitted": len(raw)-len(observed),
            "pearson_r": correlation, "complete_pair_category_counts": group_counts}


def correlation_train(raw: pd.DataFrame, payloads: dict, path: Path):
    """Pearson and Spearman on the binary TRAIN rows only (pairwise complete), the basis for keeping features."""
    splits = json.loads(payloads["Results/split_indices.json"].decode("utf-8"))
    train = splits["binary_train"]
    require(len(train) == len(set(train)) and not set(train) & set(splits["binary_test"]), "Invalid train split.")
    features = ["Age", "Sex", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"]
    frame = raw.iloc[train][features].copy()
    frame["Sex"] = frame["Sex"].map({"m": 1, "f": 0})
    require(frame["Sex"].notna().all(), "Unexpected Sex code.")
    matrices = {"Pearson": frame.corr(method="pearson"), "Spearman": frame.corr(method="spearman")}
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax, (name, matrix) in zip(axes, matrices.items()):
        image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(features)), features, rotation=90)
        ax.set_yticks(range(len(features)), features)
        for i in range(len(features)):
            for j in range(len(features)):
                value = matrix.iat[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(value) > .6 else "#203247")
        ax.set_title(f"{name} | {len(train)} dòng huấn luyện", fontsize=12)
    fig.colorbar(image, ax=axes, fraction=.025, pad=.02)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    summary = {"rows": len(train), "split": "binary_train", "pairwise_complete": True}
    for name, matrix in matrices.items():
        pairs = [(abs(matrix.iat[i, j]), features[i], features[j], float(matrix.iat[i, j]))
                 for i in range(len(features)) for j in range(i + 1, len(features))]
        pairs.sort(reverse=True)
        summary[name.lower()] = {
            "alt_ast": float(matrix.loc["ALT", "AST"]),
            "strongest_pairs": [{"pair": f"{a}-{b}", "r": r} for _, a, b, r in pairs[:5]],
            "pairs_abs_ge_0_8": [f"{a}-{b}" for v, a, b, _ in pairs if v >= .8],
        }
    return summary


def comparison_figure(comparisons: dict, metadata: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 9.6))
    fig.subplots_adjust(left=.13, right=.975, top=.76, bottom=.18, wspace=.60)
    fig.suptitle("Ten model families on training data: nested and flat cross-validation", x=.055, y=.96,
                 ha="left", fontsize=21, weight="bold")
    fig.text(.055, .91, "Nested CV: 5-fold x 2 repeats outer, 5-fold inner | Flat: 5-fold x 5 repeats | 0-1 scale",
             fontsize=12, color="#536479")
    records = {}
    for ax, task, metric, title, best_key in [
        (axes[0], "binary", "f2", "Binary classification | F2", "best_binary_model"),
        (axes[1], "multiclass", "macro_f1", "Five-class classification | Macro-F1", "best_multiclass_model"),
    ]:
        frame = comparisons[task]
        y = np.arange(len(frame))
        baseline = frame[f"flat_{metric}"].to_numpy()
        tuned = frame[f"nested_{metric}"].to_numpy()
        deviation = frame[f"nested_{metric}_std"].to_numpy()
        ax.barh(y-.19, baseline, height=.30, color="#CBD4DE", label="Flat CV mean (used to pick final parameters)")
        ax.barh(y+.19, tuned, height=.30, color="#276A91", label="Nested CV mean (main estimate)",
                xerr=deviation, error_kw={"ecolor":"#142E42", "elinewidth":1.1, "capsize":3})
        for index, (base, tuned_score) in enumerate(zip(baseline, tuned)):
            ax.text(.018, index-.19, f"{base:.3f}", va="center", fontsize=9, color="#203247")
            ax.text(.018, index+.19, f"{tuned_score:.3f}", va="center", fontsize=9, color="white", weight="bold")
        ax.set_yticks(y, SHORT_NAMES)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.04)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xlabel("Training-only CV mean score (higher is better)", fontsize=10)
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=28)
        ax.text(0, 1.015, f"Selected by highest nested mean: {metadata[best_key]}", transform=ax.transAxes,
                fontsize=10, color="#536479")
        ax.grid(axis="x", alpha=.18)
        style_axis(ax)
        rows = []
        for row in frame.to_dict("records"):
            row = {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}
            row["parameters"] = ast.literal_eval(row["parameters"])
            rows.append(row)
        records[task] = rows
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.055, .865), frameon=False,
               ncol=2, fontsize=11)
    fig.text(.055, .07,
             "Sources: Results/binary_cv_comparison.csv and Results/multiclass_cv_comparison.csv; checked against model_metadata.json.\n"
             "Error bars: +/- 1 sample standard deviation across the ten outer folds; not confidence intervals.\n"
             "Flat scores are optimistic (the same folds chose the parameters). This script does not fit or choose models.",
             fontsize=10, color="#536479", linespacing=1.65)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return records


def main():
    raw, metadata, comparisons, payloads = read_inputs()
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":"#203247", "axes.labelcolor":"#384657"})
    figures = RUNTIME / "Figures"
    results = RUNTIME / "Results"
    figures.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    names = ["eda_histograms.png", "eda_scatter_alt_ast.png", "model_cv_comparison.png", "eda_correlation_train.png"]
    hist = histograms(raw, figures / names[0])
    scatter = scatter_alt_ast(raw, metadata, figures / names[1])
    records = comparison_figure(comparisons, metadata, figures / names[2])
    correlation = correlation_train(raw, payloads, figures / names[3])
    for name, original in payloads.items():
        require(sha256((RUNTIME / name).read_bytes()) == sha256(original),
                f"Source changed during figure generation: {name}")
    script = Path(__file__).resolve()
    manifest = {
        "schema_version": 1,
        "operation": "presentation figures from saved inputs; no fitting, tuning or model replacement",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_run_id": metadata["run_id"],
        "dataset_source_as_recorded_in_metadata": metadata["dataset_source"],
        "source_files_sha256": {name: sha256(content) for name, content in payloads.items()},
        "script": str(script.relative_to(RUNTIME).as_posix()),
        "script_sha256": sha256(script.read_bytes()),
        "checks": {
            "dataset_hash_shape_classes_missingness_match_metadata": True,
            "all_ten_model_csv_scores_stds_parameters_match_metadata": True,
            "saved_selection_agrees_with_saved_nested_cv_criterion": True,
            "source_files_unchanged": True,
        },
        "scopes": {
            "eda": "Full dataset descriptive only, raw scale, missing observations omitted per plot; no imputation.",
            "train_correlation": "Binary train rows only (pairwise complete); basis for the keep-all-features decision.",
            "model_comparison": "Saved v4 nested CV (10 outer folds) and flat 5x5 CV on train; error bars are outer-fold sample std, not CI.",
            "selection": metadata["selection_rule"],
            "test_was_previously_viewed": metadata["test_was_previously_viewed"],
        },
        "outputs": {f"Figures/{name}": {"sha256":sha256((figures / name).read_bytes()), "dpi":DPI} for name in names},
        "histogram_statistics": hist,
        "scatter_statistics": scatter,
        "train_correlation": correlation,
        "comparison_records_raw_scores": records,
        "versions": {"python":platform.python_version(), "pandas":pd.__version__, "numpy":np.__version__, "matplotlib":matplotlib.__version__},
    }
    destination = results / "presentation_figures.json"
    destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"PASS: verified source inputs; generated {len(names)} figures and {destination.relative_to(RUNTIME)}")


if __name__ == "__main__":
    main()
