import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DB_PATH = "patient_records.db"
OUTPUT_DIR = "evaluation_visualizations"

BERT_TABLE = "epikrise_generation_bertscore"
ROUGE_TABLE = "epikrise_generation_rouge_bleu"

JOIN_KEYS = [
    "patient_id",
    "grouping",
    "dataset_split",
    "epikrise_block_id",
    "generator_type",
    "model_name",
]

METRIC_COLUMNS = {
    "BERTScore Precision": "bertscore_precision",
    "BERTScore Recall": "bertscore_recall",
    "BERTScore F1": "bertscore_f1",
    "ROUGE-1 F1": "rouge1_f1",
    "ROUGE-2 F1": "rouge2_f1",
    "ROUGE-L F1": "rougeL_f1",
    "BLEU": "bleu",
}

PAIR_METRICS = [
    "bertscore_precision",
    "bertscore_recall",
    "bertscore_f1",
    "rouge1_f1",
    "rouge2_f1",
    "rougeL_f1",
    "bleu",
]


def ensure_output_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_data(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)

    bert = pd.read_sql_query(f"SELECT * FROM {BERT_TABLE}", conn)
    rouge = pd.read_sql_query(f"SELECT * FROM {ROUGE_TABLE}", conn)

    conn.close()

    df = bert.merge(
        rouge,
        on=JOIN_KEYS,
        how="inner",
        validate="one_to_one",
    )

    return df


def save_summary(df: pd.DataFrame, outdir: Path) -> None:
    summary_rows = []

    for generator_type, sub in df.groupby("generator_type"):
        row = {"generator_type": generator_type, "n_rows": len(sub)}

        for label, col in METRIC_COLUMNS.items():
            row[f"{col}_mean"] = sub[col].mean()
            row[f"{col}_median"] = sub[col].median()
            row[f"{col}_std"] = sub[col].std(ddof=1)
            row[f"{col}_min"] = sub[col].min()
            row[f"{col}_max"] = sub[col].max()

        row["generated_token_count_full_mean"] = sub["generated_token_count_full"].mean()
        row["reference_token_count_full_mean"] = sub["reference_token_count_full"].mean()
        row["generated_was_truncated_rate"] = sub["generated_was_truncated"].mean()
        row["reference_was_truncated_rate"] = sub["reference_was_truncated"].mean()

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(outdir / "metric_summary_by_generator.csv", index=False)


def _get_generators(df: pd.DataFrame):
    generators = sorted(df["generator_type"].unique().tolist())
    return generators


def plot_box_and_jitter(df: pd.DataFrame, outdir: Path) -> None:
    generators = _get_generators(df)
    n_metrics = len(METRIC_COLUMNS)

    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(16, 13))
    axes = axes.flatten()

    rng = np.random.default_rng(42)

    for ax, (label, col) in zip(axes, METRIC_COLUMNS.items()):
        data = [df.loc[df["generator_type"] == g, col].dropna().values for g in generators]

        ax.boxplot(data, labels=generators, showfliers=False)

        for i, g in enumerate(generators, start=1):
            y = df.loc[df["generator_type"] == g, col].dropna().values
            x = np.full(len(y), i, dtype=float)
            x += rng.normal(0, 0.04, size=len(y))
            ax.scatter(x, y, s=10, alpha=0.25)

        ax.set_title(label)
        ax.grid(alpha=0.25)

    # hide unused axes if any
    for j in range(n_metrics, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Metric distributions by generator type: boxplots with jittered points", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "01_boxplots_with_jitter.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_histograms(df: pd.DataFrame, outdir: Path) -> None:
    generators = _get_generators(df)
    n_metrics = len(METRIC_COLUMNS)

    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(16, 13))
    axes = axes.flatten()

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for ax, (label, col) in zip(axes, METRIC_COLUMNS.items()):
        for color, g in zip(colors, generators):
            vals = df.loc[df["generator_type"] == g, col].dropna().values
            ax.hist(vals, bins=30, density=True, alpha=0.4, label=g, color=color)

        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend()

    for j in range(n_metrics, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Metric distributions by generator type: normalized histograms", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "02_histograms.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_paired_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert generator rows into paired baseline/rag_v2 rows for the same target segment.
    """
    keys_without_generator = [
        "patient_id",
        "grouping",
        "dataset_split",
        "epikrise_block_id",
        "model_name",
    ]

    baseline = df[df["generator_type"] == "baseline"].copy()
    rag = df[df["generator_type"] == "rag"].copy()

    baseline = baseline.drop(columns=["generator_type"])
    rag = rag.drop(columns=["generator_type"])

    merged = baseline.merge(
        rag,
        on=keys_without_generator,
        suffixes=("_baseline", "_rag_v2"),
        how="inner",
        validate="one_to_one",
    )

    return merged

def plot_violin_distributions(df: pd.DataFrame, outdir: Path) -> None:
    generators = _get_generators(df)
    n_metrics = len(METRIC_COLUMNS)

    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(16, 13))
    axes = axes.flatten()

    rng = np.random.default_rng(42)

    for ax, (label, col) in zip(axes, METRIC_COLUMNS.items()):
        data = [df.loc[df["generator_type"] == g, col].dropna().values for g in generators]

        violin = ax.violinplot(
            data,
            positions=np.arange(1, len(generators) + 1),
            showmeans=False,
            showmedians=True,
            showextrema=False,
        )

        for body in violin["bodies"]:
            body.set_alpha(0.5)

        for i, g in enumerate(generators, start=1):
            y = df.loc[df["generator_type"] == g, col].dropna().values
            x = np.full(len(y), i, dtype=float)
            x += rng.normal(0, 0.035, size=len(y))
            ax.scatter(x, y, s=8, alpha=0.18)

        ax.set_xticks(np.arange(1, len(generators) + 1))
        ax.set_xticklabels(generators)
        ax.set_title(label)
        ax.grid(alpha=0.25)

    for j in range(n_metrics, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Metric distributions by generator type: violin plots", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "01b_violin_plots.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

def plot_paired_scatter(df_paired: pd.DataFrame, outdir: Path) -> None:
    metric_labels = {
        "bertscore_precision": "BERTScore Precision",
        "bertscore_recall": "BERTScore Recall",
        "bertscore_f1": "BERTScore F1",
        "rouge1_f1": "ROUGE-1 F1",
        "rouge2_f1": "ROUGE-2 F1",
        "rougeL_f1": "ROUGE-L F1",
        "bleu": "BLEU",
    }

    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(16, 13))
    axes = axes.flatten()

    for ax, metric in zip(axes, PAIR_METRICS):
        x = df_paired[f"{metric}_baseline"].values
        y = df_paired[f"{metric}_rag_v2"].values

        ax.scatter(x, y, s=18, alpha=0.35)

        low = min(x.min(), y.min())
        high = max(x.max(), y.max())
        ax.plot([low, high], [low, high], linestyle="--", linewidth=1)

        ax.set_xlabel("Baseline")
        ax.set_ylabel("Rag")
        ax.set_title(metric_labels[metric])
        ax.grid(alpha=0.25)

    for j in range(len(PAIR_METRICS), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Paired comparison per epikrise segment: baseline vs Rag", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "03_paired_scatter.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_difference_histograms(df_paired: pd.DataFrame, outdir: Path) -> None:
    metric_labels = {
        "bertscore_precision": "BERTScore Precision",
        "bertscore_recall": "BERTScore Recall",
        "bertscore_f1": "BERTScore F1",
        "rouge1_f1": "ROUGE-1 F1",
        "rouge2_f1": "ROUGE-2 F1",
        "rougeL_f1": "ROUGE-L F1",
        "bleu": "BLEU",
    }

    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(16, 13))
    axes = axes.flatten()

    for ax, metric in zip(axes, PAIR_METRICS):
        diff = df_paired[f"{metric}_rag_v2"] - df_paired[f"{metric}_baseline"]
        ax.hist(diff, bins=30, alpha=0.8)
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_title(f"{metric_labels[metric]} difference (Rag - Baseline)")
        ax.grid(alpha=0.25)

    for j in range(len(PAIR_METRICS), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Per-segment score differences", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "04_difference_histograms.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_bertscore_vs_length(df: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 5))

    # Full token length vs BERTScore F1
    for g, sub in df.groupby("generator_type"):
        axes[0].scatter(
            sub["generated_token_count_full"],
            sub["bertscore_f1"],
            s=18,
            alpha=0.35,
            label=g,
        )
    axes[0].set_title("BERTScore F1 vs generated full token count")
    axes[0].set_xlabel("Generated full token count")
    axes[0].set_ylabel("BERTScore F1")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    # Truncated vs not truncated
    generators = _get_generators(df)
    grouped = []
    labels = []
    for g in generators:
        sub = df[df["generator_type"] == g]
        grouped.append(sub.loc[sub["generated_was_truncated"] == 0, "bertscore_f1"].values)
        labels.append(f"{g}\nnot truncated")
        grouped.append(sub.loc[sub["generated_was_truncated"] == 1, "bertscore_f1"].values)
        labels.append(f"{g}\ntruncated")

    axes[1].boxplot(grouped, labels=labels, showfliers=False)
    axes[1].set_title("BERTScore F1 by truncation status")
    axes[1].grid(alpha=0.25)

    # Generated full tokens distribution
    for g, sub in df.groupby("generator_type"):
        axes[2].hist(
            sub["generated_token_count_full"],
            bins=30,
            alpha=0.4,
            density=True,
            label=g,
        )
    axes[2].set_title("Generated full token count distribution")
    axes[2].set_xlabel("Generated full token count")
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(outdir / "05_bertscore_length_and_truncation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_truncation_rates(df: pd.DataFrame, outdir: Path) -> None:
    summary = (
        df.groupby("generator_type")[["generated_was_truncated", "reference_was_truncated"]]
        .mean()
        .reset_index()
    )

    x = np.arange(len(summary))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, summary["generated_was_truncated"], width, label="Generated")
    ax.bar(x + width / 2, summary["reference_was_truncated"], width, label="Reference")

    ax.set_xticks(x)
    ax.set_xticklabels(summary["generator_type"].tolist())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("BERTScore truncation rates")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(outdir / "06_truncation_rates.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_metric_correlation_heatmaps(df: pd.DataFrame, outdir: Path) -> None:
    metric_cols = list(METRIC_COLUMNS.values())

    generators = _get_generators(df)
    fig, axes = plt.subplots(nrows=1, ncols=len(generators), figsize=(7 * len(generators), 6))

    if len(generators) == 1:
        axes = [axes]

    for ax, g in zip(axes, generators):
        sub = df[df["generator_type"] == g]
        corr = sub[metric_cols].corr()

        im = ax.imshow(corr.values, vmin=-1, vmax=1)
        ax.set_xticks(np.arange(len(metric_cols)))
        ax.set_yticks(np.arange(len(metric_cols)))
        ax.set_xticklabels(metric_cols, rotation=90)
        ax.set_yticklabels(metric_cols)
        ax.set_title(f"Metric correlation heatmap: {g}")

        for i in range(len(metric_cols)):
            for j in range(len(metric_cols)):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.04)
    fig.tight_layout()
    fig.savefig(outdir / "07_metric_correlation_heatmaps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_rouge_triplet(df: pd.DataFrame, outdir: Path) -> None:
    """
    Extra focused visualization for ROUGE spread and clustering.
    """
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 5))

    for ax, metric, label in zip(
        axes,
        ["rouge1_f1", "rouge2_f1", "rougeL_f1"],
        ["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1"],
    ):
        for g, sub in df.groupby("generator_type"):
            vals = sub[metric].values
            ax.hist(vals, bins=30, alpha=0.4, density=True, label=g)
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()
    fig.savefig(outdir / "08_rouge_focus_distributions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ranked_curves(df: pd.DataFrame, outdir: Path) -> None:
    """
    Rank-ordered curves are useful for seeing spread and whether one generator
    dominates another across the full distribution.
    """
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(16, 13))
    axes = axes.flatten()

    for ax, (label, col) in zip(axes, METRIC_COLUMNS.items()):
        for g, sub in df.groupby("generator_type"):
            vals = np.sort(sub[col].dropna().values)
            ax.plot(np.arange(len(vals)), vals, label=g)
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend()

    for j in range(len(METRIC_COLUMNS), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Rank-ordered score curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "09_rank_ordered_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    outdir = ensure_output_dir(OUTPUT_DIR)

    df = load_data(DB_PATH)

    # Save merged raw data too
    df.to_csv(outdir / "merged_evaluation_rows.csv", index=False)

    save_summary(df, outdir)

    plot_box_and_jitter(df, outdir)
    plot_violin_distributions(df, outdir)
    plot_histograms(df, outdir)
    plot_rouge_triplet(df, outdir)
    plot_ranked_curves(df, outdir)

    df_paired = build_paired_dataframe(df)
    df_paired.to_csv(outdir / "paired_evaluation_rows.csv", index=False)

    plot_paired_scatter(df_paired, outdir)
    plot_difference_histograms(df_paired, outdir)

    plot_bertscore_vs_length(df, outdir)
    plot_truncation_rates(df, outdir)
    plot_metric_correlation_heatmaps(df, outdir)

    print(f"Saved visualizations to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
