import csv
import json
import logging
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)


FILTERED_LINES_CSV = "filtered_test_lines.csv"
INPUT_SPLIT_CSV = "training_labels_round5_split.csv"

MODEL_IDENTIFIER = "model_round4"
TRUST_REMOTE_CODE = False

MODEL_OUTPUT_DIR = "model_round5"
METRICS_OUTPUT_JSON = "training_metrics_round5.json"
EVALUATION_PREDICTIONS_CSV = "evaluation_predictions_round5.csv"
LOG_FILE = "train_sequence_labeler_5.log"

ROUND_ID = 5

LABELS = ["B", "I", "E", "O"]
IGNORE_INDEX = -100

WINDOW_SIZE_LINES = 32
STRIDE_LINES = 16

MAX_TOKENS_PER_WINDOW = 512
MAX_TOKENS_PER_LINE = 64

RANDOM_SEED = 1
NUM_TRAIN_EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

PER_DEVICE_TRAIN_BATCH_SIZE = 4
PER_DEVICE_EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 1

LOGGING_STEPS = 50
SAVE_TOTAL_LIMIT = 5

USE_BF16 = True
OVERWRITE_OUTPUT_DIR = False

TRAINING_OUTPUT_DIR = MODEL_OUTPUT_DIR


LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

EVAL_PREDICTION_COLUMNS = [
    "grouping",
    "patient_id",
    "reading_order",
    "textline",
    "true_label",
    "predicted_label",
    "classifier_split",
    "prob_B",
    "prob_I",
    "prob_E",
    "prob_O",
    "max_prob",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("train_sequence_labeler")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


def ensure_output_dir(logger: logging.Logger):
    output_path = Path(TRAINING_OUTPUT_DIR)
    if output_path.exists():
        if not OVERWRITE_OUTPUT_DIR:
            logger.error(
                "Output directory already exists and OVERWRITE_OUTPUT_DIR is False: %s",
                output_path.resolve(),
            )
            raise FileExistsError(
                f"Output directory already exists and overwrite is disabled: {output_path.resolve()}"
            )
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)


def parse_required_nonempty_str(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error("Skipping row %s: missing required field '%s'.", row_id, field_name)
        return None
    return str(value)


def parse_required_int(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error("Skipping row %s: missing required field '%s'.", row_id, field_name)
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.error("Skipping row %s: invalid integer in field '%s': %r.", row_id, field_name, value)
        return None


def load_filtered_lines(logger: logging.Logger):
    grouped = defaultdict(list)
    total_rows_read = 0
    invalid_rows_skipped = 0

    input_path = Path(FILTERED_LINES_CSV)
    if not input_path.exists():
        logger.error("Filtered lines CSV not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Filtered lines CSV not found: {input_path.resolve()}")

    with open(FILTERED_LINES_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_rows_read += 1

            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            reading_order = parse_required_int(row.get("reading_order"), "reading_order", row_id, logger)
            textline = parse_required_nonempty_str(row.get("textline"), "textline", row_id, logger)

            if None in (grouping, patient_id, reading_order, textline):
                invalid_rows_skipped += 1
                continue

            grouped[(grouping, patient_id)].append(
                {
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "reading_order": reading_order,
                    "textline": textline,
                }
            )

    for key in grouped:
        grouped[key].sort(key=lambda r: r["reading_order"])

    logger.info(
        "Filtered lines loaded: %d rows read, %d invalid rows skipped.",
        total_rows_read,
        invalid_rows_skipped,
    )
    return grouped


def load_split_labels_and_patient_map(logger: logging.Logger):
    total_rows_read = 0
    invalid_rows_skipped = 0

    patient_split_map = {}
    label_map = {}
    label_counts_by_split = defaultdict(Counter)
    patient_units_by_split = defaultdict(set)

    input_path = Path(INPUT_SPLIT_CSV)
    if not input_path.exists():
        logger.error("Input split CSV not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Input split CSV not found: {input_path.resolve()}")

    with open(INPUT_SPLIT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_rows_read += 1

            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            reading_order = parse_required_int(row.get("reading_order"), "reading_order", row_id, logger)
            textline = parse_required_nonempty_str(row.get("textline"), "textline", row_id, logger)
            final_label = parse_required_nonempty_str(row.get("final_label"), "final_label", row_id, logger)
            supervision_source = parse_required_nonempty_str(
                row.get("supervision_source"),
                "supervision_source",
                row_id,
                logger,
            )
            round_id = parse_required_int(row.get("round_id"), "round_id", row_id, logger)
            classifier_split = parse_required_nonempty_str(
                row.get("classifier_split"),
                "classifier_split",
                row_id,
                logger,
            )

            if None in (
                grouping,
                patient_id,
                reading_order,
                textline,
                final_label,
                supervision_source,
                round_id,
                classifier_split,
            ):
                invalid_rows_skipped += 1
                continue

            if final_label not in LABEL2ID:
                logger.error("Skipping row %s: invalid final_label %r.", row_id, final_label)
                invalid_rows_skipped += 1
                continue

            if classifier_split not in {"train", "validation", "test"}:
                logger.error("Skipping row %s: invalid classifier_split %r.", row_id, classifier_split)
                invalid_rows_skipped += 1
                continue

            patient_key = (grouping, patient_id)
            line_key = (grouping, patient_id, reading_order)

            if patient_key in patient_split_map and patient_split_map[patient_key] != classifier_split:
                raise RuntimeError(
                    f"Conflicting classifier_split for {grouping}/{patient_id}: "
                    f"{patient_split_map[patient_key]!r} vs {classifier_split!r}"
                )

            patient_split_map[patient_key] = classifier_split
            patient_units_by_split[classifier_split].add(patient_key)

            if line_key in label_map:
                raise RuntimeError(
                    f"Duplicate labeled line found for {grouping}/{patient_id}/{reading_order}."
                )

            label_map[line_key] = {
                "final_label": final_label,
                "supervision_source": supervision_source,
                "round_id": round_id,
                "classifier_split": classifier_split,
                "textline": textline,
            }
            label_counts_by_split[classifier_split][final_label] += 1

    logger.info(
        "Split/labeled rows loaded: %d rows read, %d invalid rows skipped.",
        total_rows_read,
        invalid_rows_skipped,
    )
    logger.info(
        "Patient units from split file: train=%d validation=%d test=%d",
        len(patient_units_by_split["train"]),
        len(patient_units_by_split["validation"]),
        len(patient_units_by_split["test"]),
    )
    logger.info(
        "Labeled lines by split: train=%d validation=%d test=%d",
        sum(label_counts_by_split["train"].values()),
        sum(label_counts_by_split["validation"].values()),
        sum(label_counts_by_split["test"].values()),
    )

    for split_name in ("train", "validation", "test"):
        if len(patient_units_by_split[split_name]) < 1:
            raise ValueError(f"Split '{split_name}' has no patient units.")
        if sum(label_counts_by_split[split_name].values()) < 1:
            raise ValueError(f"Split '{split_name}' has no labeled lines.")

    return patient_split_map, label_map, label_counts_by_split


def build_full_sequence_rows(filtered_grouped, patient_split_map, label_map, logger: logging.Logger):
    grouped = defaultdict(lambda: defaultdict(list))
    missing_patients = 0

    for patient_key, classifier_split in sorted(patient_split_map.items(), key=lambda x: (x[0][0], x[0][1])):
        if patient_key not in filtered_grouped:
            logger.error(
                "Patient from split/labeled file not found in filtered lines: %s/%s",
                patient_key[0],
                patient_key[1],
            )
            missing_patients += 1
            continue

        rows = filtered_grouped[patient_key]
        for row in rows:
            line_key = (row["grouping"], row["patient_id"], row["reading_order"])
            label_info = label_map.get(line_key)

            grouped[classifier_split][patient_key].append(
                {
                    "grouping": row["grouping"],
                    "patient_id": row["patient_id"],
                    "reading_order": row["reading_order"],
                    "textline": row["textline"],
                    "classifier_split": classifier_split,
                    "final_label": None if label_info is None else label_info["final_label"],
                    "supervision_source": None if label_info is None else label_info["supervision_source"],
                    "round_id": None if label_info is None else label_info["round_id"],
                    "is_labeled": label_info is not None,
                }
            )

    if missing_patients > 0:
        logger.warning("Patients missing from filtered lines: %d", missing_patients)

    for split_name in grouped:
        for patient_key in grouped[split_name]:
            grouped[split_name][patient_key].sort(key=lambda r: r["reading_order"])

    return grouped


def validate_overlay(grouped_rows, logger: logging.Logger):
    patient_units_by_split = defaultdict(set)
    labeled_counts_by_split = defaultdict(Counter)
    total_lines_by_split = Counter()

    for split_name in grouped_rows:
        for patient_key, rows in grouped_rows[split_name].items():
            patient_units_by_split[split_name].add(patient_key)
            for row in rows:
                total_lines_by_split[split_name] += 1
                if row["is_labeled"]:
                    labeled_counts_by_split[split_name][row["final_label"]] += 1

    for split_name in ("train", "validation", "test"):
        if len(patient_units_by_split[split_name]) < 1:
            raise ValueError(f"Split '{split_name}' has no patient units after overlay.")
        if sum(labeled_counts_by_split[split_name].values()) < 1:
            raise ValueError(f"Split '{split_name}' has no labeled lines after overlay.")

    logger.info(
        "Full-sequence patient units: train=%d validation=%d test=%d",
        len(patient_units_by_split["train"]),
        len(patient_units_by_split["validation"]),
        len(patient_units_by_split["test"]),
    )
    logger.info(
        "Full-sequence total lines: train=%d validation=%d test=%d",
        total_lines_by_split["train"],
        total_lines_by_split["validation"],
        total_lines_by_split["test"],
    )
    logger.info(
        "Labeled lines after overlay - train: B=%d I=%d E=%d O=%d",
        labeled_counts_by_split["train"]["B"],
        labeled_counts_by_split["train"]["I"],
        labeled_counts_by_split["train"]["E"],
        labeled_counts_by_split["train"]["O"],
    )
    logger.info(
        "Labeled lines after overlay - validation: B=%d I=%d E=%d O=%d",
        labeled_counts_by_split["validation"]["B"],
        labeled_counts_by_split["validation"]["I"],
        labeled_counts_by_split["validation"]["E"],
        labeled_counts_by_split["validation"]["O"],
    )
    logger.info(
        "Labeled lines after overlay - test: B=%d I=%d E=%d O=%d",
        labeled_counts_by_split["test"]["B"],
        labeled_counts_by_split["test"]["I"],
        labeled_counts_by_split["test"]["E"],
        labeled_counts_by_split["test"]["O"],
    )

    train_labels_present = {
        label for label, count in labeled_counts_by_split["train"].items() if count > 0
    }
    missing_from_train = [label for label in LABELS if label not in train_labels_present]
    if missing_from_train:
        logger.warning(
            "Training split is missing one or more labels after overlay: %s",
            ", ".join(missing_from_train),
        )


def compute_window_starts(num_lines: int, window_size: int, stride: int) -> List[int]:
    if num_lines <= 0:
        return []

    if num_lines <= window_size:
        return [0]

    starts = list(range(0, num_lines - window_size + 1, stride))
    last_start = num_lines - window_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def get_special_token_ids(tokenizer):
    start_token_id = tokenizer.cls_token_id
    if start_token_id is None:
        start_token_id = tokenizer.bos_token_id

    sep_token_id = tokenizer.sep_token_id
    if sep_token_id is None:
        sep_token_id = tokenizer.eos_token_id

    fallback_token_id = tokenizer.unk_token_id
    if fallback_token_id is None:
        fallback_token_id = tokenizer.pad_token_id

    if start_token_id is None or sep_token_id is None or fallback_token_id is None:
        raise ValueError("Tokenizer is missing required special token ids for this training script.")

    return start_token_id, sep_token_id, fallback_token_id


def encode_window(
    window_rows: List[dict],
    tokenizer,
    start_token_id: int,
    sep_token_id: int,
    fallback_token_id: int,
):
    input_ids = [start_token_id]
    labels = [IGNORE_INDEX]
    attention_mask = [1]

    line_positions = []
    line_metadata = []

    truncated_lines = 0
    labeled_line_count = 0

    for row in window_rows:
        line_ids = tokenizer.encode(
            row["textline"],
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_TOKENS_PER_LINE,
        )

        if len(line_ids) == 0:
            line_ids = [fallback_token_id]

        required_space = len(line_ids) + 1

        if len(input_ids) + required_space > MAX_TOKENS_PER_WINDOW:
            remaining = MAX_TOKENS_PER_WINDOW - len(input_ids) - 1
            if remaining < 1:
                truncated_lines += 1
                break

            line_ids = line_ids[:remaining]
            if len(line_ids) == 0:
                truncated_lines += 1
                break
            truncated_lines += 1

        line_start_pos = len(input_ids)

        if row["is_labeled"]:
            line_positions.append(line_start_pos)
            line_metadata.append(
                {
                    "grouping": row["grouping"],
                    "patient_id": row["patient_id"],
                    "reading_order": row["reading_order"],
                    "textline": row["textline"],
                    "true_label": row["final_label"],
                    "classifier_split": row["classifier_split"],
                }
            )
            labeled_line_count += 1

        for token_index, token_id in enumerate(line_ids):
            input_ids.append(token_id)
            attention_mask.append(1)

            if row["is_labeled"] and token_index == 0:
                labels.append(LABEL2ID[row["final_label"]])
            else:
                labels.append(IGNORE_INDEX)

        input_ids.append(sep_token_id)
        attention_mask.append(1)
        labels.append(IGNORE_INDEX)

        if len(input_ids) >= MAX_TOKENS_PER_WINDOW:
            break

    if labeled_line_count == 0:
        return None, truncated_lines

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "line_positions": line_positions,
        "line_metadata": line_metadata,
    }, truncated_lines


class WindowedLineDataset(Dataset):
    def __init__(self, examples: List[dict]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        return {
            "input_ids": example["input_ids"],
            "attention_mask": example["attention_mask"],
            "labels": example["labels"],
        }


def build_examples_for_split(split_grouped, tokenizer, split_name: str, logger: logging.Logger):
    start_token_id, sep_token_id, fallback_token_id = get_special_token_ids(tokenizer)

    examples = []
    window_count = 0
    truncated_window_count = 0
    skipped_unlabeled_only_windows = 0

    for patient_key in sorted(split_grouped.keys()):
        rows = split_grouped[patient_key]
        starts = compute_window_starts(len(rows), WINDOW_SIZE_LINES, STRIDE_LINES)

        for start_idx in starts:
            window_rows = rows[start_idx : start_idx + WINDOW_SIZE_LINES]
            encoded, truncated_lines = encode_window(
                window_rows,
                tokenizer,
                start_token_id,
                sep_token_id,
                fallback_token_id,
            )
            if encoded is None:
                skipped_unlabeled_only_windows += 1
                continue
            examples.append(encoded)
            window_count += 1
            if truncated_lines > 0:
                truncated_window_count += 1

    logger.info(
        "Built %d windows for split '%s' (%d truncated by token limit, %d unlabeled-only windows skipped).",
        window_count,
        split_name,
        truncated_window_count,
        skipped_unlabeled_only_windows,
    )
    return examples


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def aggregate_line_predictions(predictions: np.ndarray, dataset: WindowedLineDataset):
    aggregated = {}

    for example_index, example in enumerate(dataset.examples):
        example_logits = predictions[example_index]

        for line_pos, metadata in zip(example["line_positions"], example["line_metadata"]):
            probs = softmax_np(example_logits[line_pos])

            key = (
                metadata["classifier_split"],
                metadata["grouping"],
                metadata["patient_id"],
                metadata["reading_order"],
            )

            if key not in aggregated:
                aggregated[key] = {
                    "grouping": metadata["grouping"],
                    "patient_id": metadata["patient_id"],
                    "reading_order": metadata["reading_order"],
                    "textline": metadata["textline"],
                    "true_label": metadata["true_label"],
                    "classifier_split": metadata["classifier_split"],
                    "prob_sum": np.zeros(len(LABELS), dtype=np.float64),
                    "count": 0,
                }

            aggregated[key]["prob_sum"] += probs
            aggregated[key]["count"] += 1

    output_rows = []
    for _, item in aggregated.items():
        avg_probs = item["prob_sum"] / item["count"]
        pred_id = int(np.argmax(avg_probs))
        predicted_label = ID2LABEL[pred_id]
        max_prob = float(np.max(avg_probs))

        output_rows.append(
            {
                "grouping": item["grouping"],
                "patient_id": item["patient_id"],
                "reading_order": item["reading_order"],
                "textline": item["textline"],
                "true_label": item["true_label"],
                "predicted_label": predicted_label,
                "classifier_split": item["classifier_split"],
                "prob_B": float(avg_probs[LABEL2ID["B"]]),
                "prob_I": float(avg_probs[LABEL2ID["I"]]),
                "prob_E": float(avg_probs[LABEL2ID["E"]]),
                "prob_O": float(avg_probs[LABEL2ID["O"]]),
                "max_prob": max_prob,
            }
        )

    output_rows.sort(
        key=lambda r: (
            r["classifier_split"],
            r["grouping"],
            r["patient_id"],
            r["reading_order"],
        )
    )
    return output_rows


def compute_line_metrics(rows: List[dict]) -> dict:
    total = len(rows)
    correct = sum(1 for row in rows if row["true_label"] == row["predicted_label"])
    accuracy = (correct / total) if total > 0 else 0.0

    per_label = {}
    f1_values = []

    for label in LABELS:
        tp = sum(1 for row in rows if row["true_label"] == label and row["predicted_label"] == label)
        fp = sum(1 for row in rows if row["true_label"] != label and row["predicted_label"] == label)
        fn = sum(1 for row in rows if row["true_label"] == label and row["predicted_label"] != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_label[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }
        f1_values.append(f1)

    macro_f1 = float(sum(f1_values) / len(LABELS)) if LABELS else 0.0

    return {
        "line_accuracy": float(accuracy),
        "line_macro_f1": macro_f1,
        "line_count": int(total),
        "per_label": per_label,
    }


def extract_valid_spans(label_rows: List[dict]):
    spans = []
    malformed = Counter()

    i = 0
    n = len(label_rows)

    while i < n:
        label = label_rows[i]["predicted_or_true_label"]

        if label == "O":
            i += 1
            continue

        if label == "I":
            malformed["I_without_B"] += 1
            i += 1
            continue

        if label == "E":
            malformed["E_without_B"] += 1
            i += 1
            continue

        if label == "B":
            if i + 1 >= n:
                malformed["B_at_end_without_followup"] += 1
                i += 1
                continue

            if label_rows[i + 1]["predicted_or_true_label"] == "E":
                malformed["B_followed_directly_by_E"] += 1
                i += 1
                continue

            if label_rows[i + 1]["predicted_or_true_label"] != "I":
                malformed["B_without_I"] += 1
                i += 1
                continue

            j = i + 1
            while j < n and label_rows[j]["predicted_or_true_label"] == "I":
                j += 1

            if j < n and label_rows[j]["predicted_or_true_label"] == "E":
                spans.append(
                    {
                        "start_idx": i,
                        "end_idx": j,
                        "start_reading_order": label_rows[i]["reading_order"],
                        "end_reading_order": label_rows[j]["reading_order"],
                    }
                )
                i = j + 1
                continue

            malformed["B_I_not_closed_by_E"] += 1
            i += 1
            continue

    return spans, malformed


def build_patient_sequences_for_metrics(rows: List[dict], label_field: str):
    grouped = defaultdict(list)
    for row in rows:
        key = (row["classifier_split"], row["grouping"], row["patient_id"])
        grouped[key].append(row)

    for key in grouped:
        grouped[key].sort(key=lambda r: r["reading_order"])

    sequences = {}
    for key, seq_rows in grouped.items():
        converted = []
        for row in seq_rows:
            converted.append(
                {
                    "reading_order": row["reading_order"],
                    "predicted_or_true_label": row[label_field],
                }
            )
        sequences[key] = converted

    return sequences


def match_spans_relaxed(true_spans, pred_spans, tolerance: int) -> int:
    matched_true = set()
    matches = 0

    for pred_span in pred_spans:
        best_true_index = None
        best_score = None

        for true_index, true_span in enumerate(true_spans):
            if true_index in matched_true:
                continue

            if (
                abs(pred_span["start_idx"] - true_span["start_idx"]) <= tolerance
                and abs(pred_span["end_idx"] - true_span["end_idx"]) <= tolerance
            ):
                score = abs(pred_span["start_idx"] - true_span["start_idx"]) + abs(
                    pred_span["end_idx"] - true_span["end_idx"]
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_true_index = true_index

        if best_true_index is not None:
            matched_true.add(best_true_index)
            matches += 1

    return matches


def compute_segment_metrics(rows: List[dict]) -> dict:
    true_sequences = build_patient_sequences_for_metrics(rows, "true_label")
    pred_sequences = build_patient_sequences_for_metrics(rows, "predicted_label")

    exact_true_total = 0
    exact_pred_total = 0
    exact_matches = 0

    relaxed1_true_total = 0
    relaxed1_pred_total = 0
    relaxed1_matches = 0

    relaxed2_true_total = 0
    relaxed2_pred_total = 0
    relaxed2_matches = 0

    true_malformed_total = Counter()
    pred_malformed_total = Counter()

    all_keys = sorted(set(true_sequences.keys()) | set(pred_sequences.keys()))
    for key in all_keys:
        true_rows = true_sequences.get(key, [])
        pred_rows = pred_sequences.get(key, [])

        true_spans, true_malformed = extract_valid_spans(true_rows)
        pred_spans, pred_malformed = extract_valid_spans(pred_rows)

        true_malformed_total.update(true_malformed)
        pred_malformed_total.update(pred_malformed)

        exact_true_total += len(true_spans)
        exact_pred_total += len(pred_spans)
        relaxed1_true_total += len(true_spans)
        relaxed1_pred_total += len(pred_spans)
        relaxed2_true_total += len(true_spans)
        relaxed2_pred_total += len(pred_spans)

        true_set = {(span["start_idx"], span["end_idx"]) for span in true_spans}
        pred_set = {(span["start_idx"], span["end_idx"]) for span in pred_spans}
        exact_matches += len(true_set & pred_set)

        relaxed1_matches += match_spans_relaxed(true_spans, pred_spans, tolerance=1)
        relaxed2_matches += match_spans_relaxed(true_spans, pred_spans, tolerance=2)

    def prf1(matches, pred_total, true_total):
        precision = matches / pred_total if pred_total > 0 else 0.0
        recall = matches / true_total if true_total > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "true_span_count": int(true_total),
            "pred_span_count": int(pred_total),
            "matched_span_count": int(matches),
        }

    return {
        "exact": prf1(exact_matches, exact_pred_total, exact_true_total),
        "relaxed_tolerance_1": prf1(relaxed1_matches, relaxed1_pred_total, relaxed1_true_total),
        "relaxed_tolerance_2": prf1(relaxed2_matches, relaxed2_pred_total, relaxed2_true_total),
        "true_malformed_counts": {k: int(v) for k, v in true_malformed_total.items()},
        "pred_malformed_counts": {k: int(v) for k, v in pred_malformed_total.items()},
    }


def evaluate_aggregated_rows(rows: List[dict]) -> dict:
    return {
        **compute_line_metrics(rows),
        "segment_metrics": compute_segment_metrics(rows),
    }


def build_inference_trainer(model, tokenizer):
    args = TrainingArguments(
        output_dir=str(Path(TRAINING_OUTPUT_DIR) / "inference_tmp"),
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        dataloader_num_workers=0,
        report_to=[],
        disable_tqdm=False,
        bf16=USE_BF16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        remove_unused_columns=True,
    )
    collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=IGNORE_INDEX,
    )
    return Trainer(model=model, args=args, data_collator=collator)


def load_model_and_tokenizer(model_path: str, logger: logging.Logger):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=TRUST_REMOTE_CODE)

    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=TRUST_REMOTE_CODE,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    logger.info("Loaded model/tokenizer from: %s", model_path)
    return model, tokenizer


def evaluate_checkpoint(checkpoint_path: str, validation_examples: List[dict], logger: logging.Logger):
    model, tokenizer = load_model_and_tokenizer(checkpoint_path, logger)
    validation_dataset = WindowedLineDataset(validation_examples)
    trainer = build_inference_trainer(model, tokenizer)

    pred_output = trainer.predict(validation_dataset)
    validation_rows = aggregate_line_predictions(pred_output.predictions, validation_dataset)
    validation_metrics = evaluate_aggregated_rows(validation_rows)

    del trainer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return validation_metrics, validation_rows


def list_checkpoints(output_dir: str) -> List[str]:
    output_path = Path(output_dir)
    checkpoints = []
    for child in output_path.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            checkpoints.append(child)

    def checkpoint_step(path_obj: Path):
        try:
            return int(path_obj.name.split("-")[-1])
        except ValueError:
            return math.inf

    checkpoints.sort(key=checkpoint_step)
    return [str(path) for path in checkpoints]


def write_evaluation_predictions(rows: List[dict]):
    with open(EVALUATION_PREDICTIONS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main():
    logger = setup_logger()
    logger.info("Starting sequence labeler training with full filtered sequences and label overlay.")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    ensure_output_dir(logger)

    filtered_grouped = load_filtered_lines(logger)
    patient_split_map, label_map, _ = load_split_labels_and_patient_map(logger)
    grouped = build_full_sequence_rows(filtered_grouped, patient_split_map, label_map, logger)
    validate_overlay(grouped, logger)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_IDENTIFIER, trust_remote_code=TRUST_REMOTE_CODE)

    train_examples = build_examples_for_split(grouped["train"], tokenizer, "train", logger)
    validation_examples = build_examples_for_split(grouped["validation"], tokenizer, "validation", logger)
    test_examples = build_examples_for_split(grouped["test"], tokenizer, "test", logger)

    if len(train_examples) == 0 or len(validation_examples) == 0 or len(test_examples) == 0:
        raise ValueError("One or more dataset splits produced zero usable windows; cannot continue training.")

    train_dataset = WindowedLineDataset(train_examples)

    config = AutoConfig.from_pretrained(
        MODEL_IDENTIFIER,
        trust_remote_code=TRUST_REMOTE_CODE,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_IDENTIFIER,
        config=config,
        trust_remote_code=TRUST_REMOTE_CODE,
    )

    collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=IGNORE_INDEX,
    )

    training_args = TrainingArguments(
        output_dir=TRAINING_OUTPUT_DIR,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        logging_steps=LOGGING_STEPS,
        save_strategy="epoch",
        eval_strategy="no",
        save_total_limit=SAVE_TOTAL_LIMIT,
        report_to=[],
        dataloader_num_workers=0,
        bf16=USE_BF16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        seed=RANDOM_SEED,
        remove_unused_columns=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
    )

    logger.info("Training starts.")
    train_result = trainer.train()
    trainer.save_state()

    checkpoints = list_checkpoints(TRAINING_OUTPUT_DIR)
    if not checkpoints:
        raise RuntimeError("No checkpoints were created during training.")

    logger.info(
        "Evaluating %d checkpoints on validation data to select the best by line macro F1.",
        len(checkpoints),
    )

    checkpoint_results = []
    best_checkpoint = None
    best_validation_macro_f1 = -1.0
    best_validation_metrics = None
    best_validation_rows = None

    for checkpoint_path in checkpoints:
        validation_metrics, validation_rows = evaluate_checkpoint(checkpoint_path, validation_examples, logger)
        validation_macro_f1 = validation_metrics["line_macro_f1"]

        checkpoint_results.append(
            {
                "checkpoint_path": checkpoint_path,
                "validation_line_macro_f1": float(validation_macro_f1),
                "validation_metrics": validation_metrics,
            }
        )

        logger.info(
            "Checkpoint %s validation line macro F1: %.6f",
            checkpoint_path,
            validation_macro_f1,
        )

        if validation_macro_f1 > best_validation_macro_f1:
            best_validation_macro_f1 = validation_macro_f1
            best_checkpoint = checkpoint_path
            best_validation_metrics = validation_metrics
            best_validation_rows = validation_rows

    if best_checkpoint is None:
        raise RuntimeError("Failed to select a best checkpoint.")

    logger.info("Best checkpoint selected: %s", best_checkpoint)

    best_model, best_tokenizer = load_model_and_tokenizer(best_checkpoint, logger)
    best_model.save_pretrained(TRAINING_OUTPUT_DIR)
    best_tokenizer.save_pretrained(TRAINING_OUTPUT_DIR)

    test_dataset = WindowedLineDataset(test_examples)
    inference_trainer = build_inference_trainer(best_model, best_tokenizer)

    test_pred_output = inference_trainer.predict(test_dataset)
    test_rows = aggregate_line_predictions(test_pred_output.predictions, test_dataset)
    test_metrics = evaluate_aggregated_rows(test_rows)

    all_eval_rows = sorted(
        (best_validation_rows or []) + test_rows,
        key=lambda r: (
            r["classifier_split"],
            r["grouping"],
            r["patient_id"],
            r["reading_order"],
        ),
    )
    write_evaluation_predictions(all_eval_rows)

    metrics_payload = {
        "round_id": ROUND_ID,
        "model_identifier": MODEL_IDENTIFIER,
        "training_output_dir": TRAINING_OUTPUT_DIR,
        "best_checkpoint": best_checkpoint,
        "checkpoint_selection_metric": "validation_macro_f1",
        "training_args": {
            "window_size_lines": WINDOW_SIZE_LINES,
            "stride_lines": STRIDE_LINES,
            "max_tokens_per_window": MAX_TOKENS_PER_WINDOW,
            "max_tokens_per_line": MAX_TOKENS_PER_LINE,
            "num_train_epochs": NUM_TRAIN_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "per_device_train_batch_size": PER_DEVICE_TRAIN_BATCH_SIZE,
            "per_device_eval_batch_size": PER_DEVICE_EVAL_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "random_seed": RANDOM_SEED,
            "use_bf16": bool(USE_BF16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            "trust_remote_code": TRUST_REMOTE_CODE,
        },
        "dataset_summary": {
            "train_window_count": len(train_examples),
            "validation_window_count": len(validation_examples),
            "test_window_count": len(test_examples),
            "train_labeled_line_count": sum(len(ex["line_metadata"]) for ex in train_examples),
            "validation_labeled_line_count": sum(len(ex["line_metadata"]) for ex in validation_examples),
            "test_labeled_line_count": sum(len(ex["line_metadata"]) for ex in test_examples),
        },
        "train_result_metrics": dict(train_result.metrics),
        "validation_metrics": best_validation_metrics,
        "test_metrics": test_metrics,
        "checkpoint_results": checkpoint_results,
    }

    with open(METRICS_OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(metrics_payload), f, ensure_ascii=False, indent=2)

    logger.info("Training finished successfully.")
    logger.info("Model output dir: %s", Path(TRAINING_OUTPUT_DIR).resolve())
    logger.info("Metrics JSON: %s", Path(METRICS_OUTPUT_JSON).resolve())
    logger.info("Evaluation predictions CSV: %s", Path(EVALUATION_PREDICTIONS_CSV).resolve())
    logger.info("Best checkpoint: %s", best_checkpoint)
    logger.info("Best validation line macro F1: %.6f", best_validation_macro_f1)


if __name__ == "__main__":
    main()
