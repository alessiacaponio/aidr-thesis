import csv
import logging
from collections import defaultdict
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
)


FILTERED_LINES_CSV = "filtered_test_lines.csv"
REVIEWED_SEGMENT_FILES = [
    "reviewed_segments_round1.csv",
    "reviewed_segments_round2.csv",
    "reviewed_segments_round3.csv",
    "reviewed_segments_round4.csv",
    "reviewed_segments_round5.csv",
]

MODEL_DIR = "model_round5"
OUTPUT_CSV = "predicted_line_labels_round6.csv"
LOG_FILE = "predict_line_labels_5.log"

PREDICTION_ROUND = 6
TRUST_REMOTE_CODE = False

LABELS = ["B", "I", "E", "O"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

WINDOW_SIZE_LINES = 32
STRIDE_LINES = 16

MAX_TOKENS_PER_WINDOW = 512
MAX_TOKENS_PER_LINE = 64

PER_DEVICE_EVAL_BATCH_SIZE = 4
USE_BF16 = True

OUTPUT_COLUMNS = [
    "grouping",
    "patient_id",
    "reading_order",
    "textline",
    "predicted_label",
    "prob_B",
    "prob_I",
    "prob_E",
    "prob_O",
    "max_prob",
    "region_id",
    "prediction_round",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("predict_line_labels")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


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
        logger.error("Filtered lines file not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Filtered lines file not found: {input_path.resolve()}")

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


def load_reviewed_spans(logger: logging.Logger):
    excluded_spans = defaultdict(list)
    total_rows_read = 0
    invalid_rows_skipped = 0

    for reviewed_file in REVIEWED_SEGMENT_FILES:
        reviewed_path = Path(reviewed_file)
        if not reviewed_path.exists():
            logger.error("Reviewed segment file not found: %s", reviewed_path.resolve())
            raise FileNotFoundError(f"Reviewed segment file not found: {reviewed_path.resolve()}")

        with open(reviewed_file, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_id, row in enumerate(reader, start=2):
                total_rows_read += 1

                grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
                patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
                start_reading_order = parse_required_int(
                    row.get("start_reading_order"),
                    "start_reading_order",
                    row_id,
                    logger,
                )
                end_reading_order = parse_required_int(
                    row.get("end_reading_order"),
                    "end_reading_order",
                    row_id,
                    logger,
                )
                review_label = parse_required_nonempty_str(
                    row.get("review_label"),
                    "review_label",
                    row_id,
                    logger,
                )

                if None in (grouping, patient_id, start_reading_order, end_reading_order, review_label):
                    invalid_rows_skipped += 1
                    continue

                if review_label not in {"YES", "NO", "UNCERTAIN"}:
                    logger.error("Skipping reviewed row %s: invalid review_label %r.", row_id, review_label)
                    invalid_rows_skipped += 1
                    continue

                if review_label in {"NO", "UNCERTAIN"}:
                    continue

                excluded_spans[(grouping, patient_id)].append((start_reading_order, end_reading_order))

    logger.info(
        "Reviewed spans loaded: %d rows read, %d invalid rows skipped.",
        total_rows_read,
        invalid_rows_skipped,
    )
    return excluded_spans


def build_unlabeled_regions(grouped_lines, excluded_spans, logger: logging.Logger):
    regions = []
    total_excluded_lines = 0
    patients_with_regions = 0

    for key in sorted(grouped_lines.keys(), key=lambda x: (x[0], x[1])):
        rows = grouped_lines[key]
        spans = excluded_spans.get(key, [])

        excluded_mask = [False] * len(rows)

        if spans:
            reading_order_to_idx = {row["reading_order"]: idx for idx, row in enumerate(rows)}

            for start_order, end_order in spans:
                for idx, row in enumerate(rows):
                    if start_order <= row["reading_order"] <= end_order:
                        if not excluded_mask[idx]:
                            excluded_mask[idx] = True
                            total_excluded_lines += 1

        current_region = []
        for idx, row in enumerate(rows):
            if excluded_mask[idx]:
                if current_region:
                    regions.append(current_region)
                    current_region = []
                continue
            current_region.append(row)

        if current_region:
            regions.append(current_region)

    numbered_regions = []
    for region_id, region_rows in enumerate(regions, start=1):
        numbered_regions.append(
            {
                "region_id": region_id,
                "grouping": region_rows[0]["grouping"],
                "patient_id": region_rows[0]["patient_id"],
                "rows": region_rows,
            }
        )

    patients_with_regions = len({(r["grouping"], r["patient_id"]) for r in numbered_regions})

    logger.info("Total lines excluded due to prior review: %d", total_excluded_lines)
    logger.info("Total unlabeled regions created: %d", len(numbered_regions))
    logger.info("Total patients contributing unlabeled regions: %d", patients_with_regions)

    return numbered_regions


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
        raise ValueError("Tokenizer is missing required special token ids for inference.")

    return start_token_id, sep_token_id, fallback_token_id


def encode_window(window_rows, tokenizer, start_token_id, sep_token_id, fallback_token_id):
    input_ids = [start_token_id]
    attention_mask = [1]
    line_positions = []
    line_metadata = []

    for row in window_rows:
        line_ids = tokenizer.encode(
            row["textline"],
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_TOKENS_PER_LINE,
        )

        if len(line_ids) == 0:
            line_ids = [fallback_token_id]

        required_space = len(line_ids) + 1  # line tokens + separator
        if len(input_ids) + required_space > MAX_TOKENS_PER_WINDOW:
            remaining = MAX_TOKENS_PER_WINDOW - len(input_ids) - 1
            if remaining < 1:
                break
            line_ids = line_ids[:remaining]
            if len(line_ids) == 0:
                break

        line_start_pos = len(input_ids)
        line_positions.append(line_start_pos)
        line_metadata.append(
            {
                "grouping": row["grouping"],
                "patient_id": row["patient_id"],
                "reading_order": row["reading_order"],
                "textline": row["textline"],
                "region_id": row["region_id"],
            }
        )

        input_ids.extend(line_ids)
        attention_mask.extend([1] * len(line_ids))

        input_ids.append(sep_token_id)
        attention_mask.append(1)

        if len(input_ids) >= MAX_TOKENS_PER_WINDOW:
            break

    if len(line_metadata) == 0:
        return None

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "line_positions": line_positions,
        "line_metadata": line_metadata,
    }


class InferenceWindowDataset(Dataset):
    def __init__(self, examples: List[dict]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        return {
            "input_ids": example["input_ids"],
            "attention_mask": example["attention_mask"],
        }


def build_inference_examples(regions, tokenizer, logger: logging.Logger):
    start_token_id, sep_token_id, fallback_token_id = get_special_token_ids(tokenizer)

    examples = []
    total_windows = 0
    total_predicted_lines = 0

    for region in regions:
        region_rows = region["rows"]
        starts = compute_window_starts(len(region_rows), WINDOW_SIZE_LINES, STRIDE_LINES)

        for start_idx in starts:
            window_rows = []
            for row in region_rows[start_idx : start_idx + WINDOW_SIZE_LINES]:
                row_copy = dict(row)
                row_copy["region_id"] = region["region_id"]
                window_rows.append(row_copy)

            encoded = encode_window(
                window_rows,
                tokenizer,
                start_token_id,
                sep_token_id,
                fallback_token_id,
            )
            if encoded is None:
                continue

            examples.append(encoded)
            total_windows += 1

        total_predicted_lines += len(region_rows)

    logger.info("Total unlabeled lines to predict: %d", total_predicted_lines)
    logger.info("Total windows to run through model: %d", total_windows)
    return examples


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def aggregate_predictions(predictions: np.ndarray, dataset: InferenceWindowDataset):
    aggregated = {}

    for example_index, example in enumerate(dataset.examples):
        example_logits = predictions[example_index]

        for line_pos, metadata in zip(example["line_positions"], example["line_metadata"]):
            probs = softmax_np(example_logits[line_pos])

            key = (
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
                    "region_id": metadata["region_id"],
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
                "predicted_label": predicted_label,
                "prob_B": float(avg_probs[LABEL2ID["B"]]),
                "prob_I": float(avg_probs[LABEL2ID["I"]]),
                "prob_E": float(avg_probs[LABEL2ID["E"]]),
                "prob_O": float(avg_probs[LABEL2ID["O"]]),
                "max_prob": max_prob,
                "region_id": item["region_id"],
                "prediction_round": PREDICTION_ROUND,
            }
        )

    output_rows.sort(key=lambda r: (r["grouping"], r["patient_id"], r["reading_order"]))
    return output_rows


def write_output(rows):
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    logger = setup_logger()
    logger.info("Starting line-level prediction on unlabeled regions.")

    grouped_lines = load_filtered_lines(logger)
    excluded_spans = load_reviewed_spans(logger)
    regions = build_unlabeled_regions(grouped_lines, excluded_spans, logger)

    model_path = Path(MODEL_DIR)
    if not model_path.exists():
        logger.error("Model directory not found: %s", model_path.resolve())
        raise FileNotFoundError(f"Model directory not found: {model_path.resolve()}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=TRUST_REMOTE_CODE)

    config = AutoConfig.from_pretrained(MODEL_DIR, trust_remote_code=TRUST_REMOTE_CODE)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_DIR,
        config=config,
        trust_remote_code=TRUST_REMOTE_CODE,
    )

    inference_examples = build_inference_examples(regions, tokenizer, logger)

    if len(inference_examples) == 0:
        write_output([])
        logger.info("No unlabeled regions available for prediction. Wrote header-only output.")
        logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
        return

    dataset = InferenceWindowDataset(inference_examples)
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer, padding=True)

    training_args = TrainingArguments(
        output_dir=str(Path(MODEL_DIR) / "prediction_tmp"),
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        dataloader_num_workers=0,
        report_to=[],
        disable_tqdm=False,
        bf16=USE_BF16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        remove_unused_columns=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=collator,
    )

    pred_output = trainer.predict(dataset)
    output_rows = aggregate_predictions(pred_output.predictions, dataset)
    write_output(output_rows)

    logger.info("Finished line-level prediction.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Total predicted lines written: %d", len(output_rows))


if __name__ == "__main__":
    main()
