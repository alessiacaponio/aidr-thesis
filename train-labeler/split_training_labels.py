import csv
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path


INPUT_CSV = "training_labels_round1.csv"
OUTPUT_CSV = "training_labels_round1_split.csv"
LOG_FILE = "split_training_labels.log"

RANDOM_SEED = 1

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

OUTPUT_COLUMNS = [
    "grouping",
    "patient_id",
    "reading_order",
    "textline",
    "final_label",
    "supervision_source",
    "round_id",
    "classifier_split",
]

VALID_LABELS = {"B", "I", "E", "O"}
VALID_SPLITS = {"train", "validation", "test"}


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("split_training_labels")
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
        logger.error(
            "Skipping row %s: missing required field '%s'.",
            row_id,
            field_name,
        )
        return None
    return str(value)


def parse_required_int(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error(
            "Skipping row %s: missing required field '%s'.",
            row_id,
            field_name,
        )
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.error(
            "Skipping row %s: invalid integer in required field '%s': %r.",
            row_id,
            field_name,
            value,
        )
        return None


def load_training_rows(logger: logging.Logger):
    rows = []
    total_rows_read = 0
    invalid_rows_skipped = 0

    input_path = Path(INPUT_CSV)
    if not input_path.exists():
        logger.error("Training labels file not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Training labels file not found: {input_path.resolve()}")

    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_rows_read += 1

            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            if grouping is None:
                invalid_rows_skipped += 1
                continue

            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            if patient_id is None:
                invalid_rows_skipped += 1
                continue

            reading_order = parse_required_int(row.get("reading_order"), "reading_order", row_id, logger)
            if reading_order is None:
                invalid_rows_skipped += 1
                continue

            textline = row.get("textline")
            if textline is None or str(textline).strip() == "":
                logger.error(
                    "Skipping row %s: missing, empty, or whitespace-only textline.",
                    row_id,
                )
                invalid_rows_skipped += 1
                continue

            final_label = parse_required_nonempty_str(row.get("final_label"), "final_label", row_id, logger)
            if final_label is None or final_label not in VALID_LABELS:
                logger.error(
                    "Skipping row %s: invalid final_label %r.",
                    row_id,
                    row.get("final_label"),
                )
                invalid_rows_skipped += 1
                continue

            supervision_source = parse_required_nonempty_str(
                row.get("supervision_source"),
                "supervision_source",
                row_id,
                logger,
            )
            if supervision_source is None:
                invalid_rows_skipped += 1
                continue

            round_id = parse_required_int(row.get("round_id"), "round_id", row_id, logger)
            if round_id is None:
                invalid_rows_skipped += 1
                continue

            rows.append(
                {
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "reading_order": reading_order,
                    "textline": str(textline),
                    "final_label": final_label,
                    "supervision_source": supervision_source,
                    "round_id": round_id,
                }
            )

    logger.info(
        "Training rows loaded: %d rows read, %d invalid rows skipped.",
        total_rows_read,
        invalid_rows_skipped,
    )
    return rows


def compute_split_counts(num_patients: int):
    if num_patients < 3:
        return None

    train_count = max(1, round(num_patients * TRAIN_RATIO))
    validation_count = max(1, round(num_patients * VALIDATION_RATIO))

    if train_count + validation_count > num_patients - 1:
        overflow = (train_count + validation_count) - (num_patients - 1)
        while overflow > 0:
            if train_count >= validation_count and train_count > 1:
                train_count -= 1
            elif validation_count > 1:
                validation_count -= 1
            elif train_count > 1:
                train_count -= 1
            overflow -= 1

    test_count = num_patients - train_count - validation_count

    if test_count < 1:
        needed = 1 - test_count
        while needed > 0:
            if train_count >= validation_count and train_count > 1:
                train_count -= 1
            elif validation_count > 1:
                validation_count -= 1
            elif train_count > 1:
                train_count -= 1
            needed -= 1
        test_count = num_patients - train_count - validation_count

    if min(train_count, validation_count, test_count) < 1:
        return None

    return train_count, validation_count, test_count


def assign_patient_splits(rows, logger: logging.Logger):
    patient_units = sorted({(row["grouping"], row["patient_id"]) for row in rows})
    num_patients = len(patient_units)

    if num_patients < 3:
        logger.error(
            "Cannot create valid train/validation/test split: only %d patient units found. At least 3 are required.",
            num_patients,
        )
        return {}, num_patients

    split_counts = compute_split_counts(num_patients)
    if split_counts is None:
        logger.error(
            "Failed to compute a valid split with at least one patient unit in each split for %d patient units.",
            num_patients,
        )
        return {}, num_patients

    train_count, validation_count, test_count = split_counts

    rng = random.Random(RANDOM_SEED)
    shuffled = patient_units[:]
    rng.shuffle(shuffled)

    assignments = {}
    train_patients = shuffled[:train_count]
    validation_patients = shuffled[train_count : train_count + validation_count]
    test_patients = shuffled[train_count + validation_count :]

    for patient_unit in train_patients:
        assignments[patient_unit] = "train"
    for patient_unit in validation_patients:
        assignments[patient_unit] = "validation"
    for patient_unit in test_patients:
        assignments[patient_unit] = "test"

    logger.info(
        "Patient split counts: train=%d validation=%d test=%d (total=%d).",
        len(train_patients),
        len(validation_patients),
        len(test_patients),
        num_patients,
    )

    return assignments, num_patients


def write_output(rows, patient_split_map):
    output_rows = []

    for row in rows:
        patient_key = (row["grouping"], row["patient_id"])
        classifier_split = patient_split_map.get(patient_key)
        if classifier_split is None:
            continue

        output_rows.append(
            {
                "grouping": row["grouping"],
                "patient_id": row["patient_id"],
                "reading_order": row["reading_order"],
                "textline": row["textline"],
                "final_label": row["final_label"],
                "supervision_source": row["supervision_source"],
                "round_id": row["round_id"],
                "classifier_split": classifier_split,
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

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    return output_rows


def log_summary(output_rows, num_patients, logger: logging.Logger):
    patient_counts = Counter()
    line_counts = Counter()
    label_counts_by_split = defaultdict(Counter)

    seen_patients = defaultdict(set)

    for row in output_rows:
        split_name = row["classifier_split"]
        patient_key = (row["grouping"], row["patient_id"])
        seen_patients[split_name].add(patient_key)
        line_counts[split_name] += 1
        label_counts_by_split[split_name][row["final_label"]] += 1

    for split_name in VALID_SPLITS:
        patient_counts[split_name] = len(seen_patients[split_name])

    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Total unique patient units: %d", num_patients)
    logger.info(
        "Patient units by split: train=%d validation=%d test=%d",
        patient_counts["train"],
        patient_counts["validation"],
        patient_counts["test"],
    )
    logger.info(
        "Line counts by split: train=%d validation=%d test=%d",
        line_counts["train"],
        line_counts["validation"],
        line_counts["test"],
    )

    for split_name in ("train", "validation", "test"):
        logger.info(
            "Label counts for %s: B=%d I=%d E=%d O=%d",
            split_name,
            label_counts_by_split[split_name]["B"],
            label_counts_by_split[split_name]["I"],
            label_counts_by_split[split_name]["E"],
            label_counts_by_split[split_name]["O"],
        )


def main():
    logger = setup_logger()
    logger.info("Starting patient-level split of training labels.")

    rows = load_training_rows(logger)

    patient_split_map, num_patients = assign_patient_splits(rows, logger)
    if not patient_split_map:
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
        logger.error(
            "No valid split could be created. Wrote empty output with headers only: %s",
            Path(OUTPUT_CSV).resolve(),
        )
        return

    output_rows = write_output(rows, patient_split_map)
    log_summary(output_rows, num_patients, logger)

    logger.info("Finished patient-level split of training labels.")


if __name__ == "__main__":
    main()
