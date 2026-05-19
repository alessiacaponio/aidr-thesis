import sqlite3
import pandas as pd
from transformers import AutoTokenizer

AIDR_DB = "aidr.db"
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
TOKENIZER_NAME = "NbAiLab/nb-sbert-base"

conn = sqlite3.connect(AIDR_DB)

df = pd.read_sql("""
SELECT
    patient_id,
    grouping,
    dataset_split,
    is_epikrise_block,
    epikrise_block_id,
    epikrise_date,
    textline,
    average_text_conf
FROM patient_records
ORDER BY grouping, dataset_split, patient_id;
""", conn)

conn.close()

print(f"Loaded {len(df)} lines.")

# Use only train for threshold selection.
df = df[df["dataset_split"] == "train"].copy()

print(f"Using {len(df)} train lines for threshold comparison.")

def alpha_ratio(text):
    letters = sum(c.isalpha() for c in text)
    return letters / len(text) if len(text) > 0 else 0

def digit_ratio(text):
    digits = sum(c.isdigit() for c in text)
    return digits / len(text) if len(text) > 0 else 0

def punct_ratio(text):
    punct = sum(not c.isalnum() and not c.isspace() for c in text)
    return punct / len(text) if len(text) > 0 else 0


df["char_length"] = df["textline"].str.len()
df["alpha_ratio"] = df["textline"].apply(alpha_ratio)
df["digit_ratio"] = df["textline"].apply(digit_ratio)
df["punct_ratio"] = df["textline"].apply(punct_ratio)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    TOKENIZER_NAME,
    trust_remote_code=True
)

df["n_tokens"] = df["textline"].apply(
    lambda x: len(tokenizer.tokenize(x))
)

overall_results = []
for threshold in THRESHOLDS:
    print(f"Processing threshold {threshold}")

    work_df = df.copy()
    work_df["ignored_lines"] = (work_df["average_text_conf"] < threshold).astype(int)

    junk_summary = work_df.groupby("ignored_lines")[
        ["char_length", "alpha_ratio", "digit_ratio", "punct_ratio"]
    ].mean().reset_index()

    junk_summary["threshold"] = threshold
    junk_summary["dataset_split"] = "train"

    junk_summary.to_csv(
        f"junk_metrics_train_threshold_{threshold}.csv",
        index=False
    )

    token_stats = (
        work_df.groupby(["patient_id", "grouping", "dataset_split", "ignored_lines"])["n_tokens"]
            .sum()
            .reset_index()
    )

    token_pivot = token_stats.pivot_table(
        index=["patient_id", "grouping", "dataset_split"],
        columns="ignored_lines",
        values="n_tokens",
        fill_value=0
    ).reset_index()

    if 0 not in token_pivot.columns:
        token_pivot[0] = 0
    if 1 not in token_pivot.columns:
        token_pivot[1] = 0

    token_pivot = token_pivot.rename(
        columns={
            0: "tokens_kept",
            1: "tokens_removed",
        }
    )

    token_pivot["percent_tokens_removed"] = (
        token_pivot["tokens_removed"] /
        (token_pivot["tokens_kept"] + token_pivot["tokens_removed"]).replace(0, pd.NA)
    ) * 100

    token_pivot.to_csv(
        f"token_stats_per_patient_train_threshold_{threshold}.csv",
        index=False
    )

    epi_stats = (
        work_df.groupby(["is_epikrise_block", "ignored_lines"])["n_tokens"]
        .sum()
        .reset_index()
    )

    epi_pivot = epi_stats.pivot_table(
        index="is_epikrise_block",
        columns="ignored_lines",
        values="n_tokens",
        fill_value=0
    ).reset_index()

    if 0 not in epi_pivot.columns:
        epi_pivot[0] = 0
    if 1 not in epi_pivot.columns:
        epi_pivot[1] = 0

    epi_pivot = epi_pivot.rename(
        columns={
            0: "tokens_kept",
            1: "tokens_removed",
        }
    )

    epi_pivot["percent_tokens_removed"] = (
        epi_pivot["tokens_removed"] /
        (epi_pivot["tokens_kept"] + epi_pivot["tokens_removed"]).replace(0, pd.NA)
    ) * 100

    epi_pivot["threshold"] = threshold
    epi_pivot["dataset_split"] = "train"

    epi_pivot.to_csv(
        f"epikrise_vs_other_train_threshold_{threshold}.csv",
        index=False
    )

    group_token_summary = (
        token_pivot.groupby("grouping")["percent_tokens_removed"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )

    group_token_summary["threshold"] = threshold
    group_token_summary["dataset_split"] = "train"

    group_token_summary.to_csv(
        f"group_token_summary_train_threshold_{threshold}.csv",
        index=False
    )

    overall_line_removed = work_df["ignored_lines"].mean() * 100
    
    total_tokens_kept = token_pivot["tokens_kept"].sum()
    total_tokens_removed = token_pivot["tokens_removed"].sum()

    overall_token_removed = (
        total_tokens_removed / (total_tokens_kept + total_tokens_removed)
    ) * 100 if (total_tokens_kept + total_tokens_removed) > 0 else 0.0

    overall_results.append({
        "dataset_split": "train",
        "threshold": threshold,
        "line_removal_percent": overall_line_removed,
        "token_removal_percent": overall_token_removed
    })

overall_df = pd.DataFrame(overall_results)
overall_df.to_csv("overall_threshold_comparison_train.csv", index=False)
