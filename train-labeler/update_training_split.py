import csv
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path


CURRENT_TRAINING_LABELS_CSV = "training_labels_round5.csv"
PREVIOUS_SPLIT_CSV = "training_labels_round4_split.csv"
OUTPUT_CSV = "training_labels_round5_split.csv"
LOG_FILE = "update_training_split_5.log"

RANDOM_SEED = 1

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

VALID_LABELS = {"B", "I", "E", "O"}
VALID_SPLITS = {"train", "validation", "test"}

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


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("update_training_split")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


def write_header_only_output():
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()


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


def load_current_labels(logger: logging.Logger):
    rows = []
    total_rows_read = 0
    invalid_rows_skipped = 0

    path = Path(CURRENT_TRAINING_LABELS_CSV)
    if not path.exists():
        logger.error("Current training labels file not found: %s", path.resolve())
        raise FileNotFoundError(f"Current training labels file not found: {path.resolve()}")

    with open(CURRENT_TRAINING_LABELS_CSV, newline="", encoding="utf-8") as f:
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

            if None in (
                grouping,
                patient_id,
                reading_order,
                textline,
                final_label,
                supervision_source,
                round_id,
            ):
                invalid_rows_skipped += 1
                continue

            if final_label not in VALID_LABELS:
                logger.error("Skipping row %s: invalid final_label %r.", row_id, final_label)
                invalid_rows_skipped += 1
                continue

            rows.append(
                {
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "reading_order": reading_order,
                    "textline": textline,
                    "final_label": final_label,
                    "supervision_source": supervision_source,
                    "round_id": round_id,
                }
            )

    logger.info(
        "Current labels loaded: %d rows read, %d invalid rows skipped.",
        total_rows_read,
        invalid_rows_skipped,
    )
    return rows


def load_previous_split_assignments(logger: logging.Logger):
    assignments = {}
    total_rows_read = 0
    invalid_rows_skipped = 0

    path = Path(PREVIOUS_SPLIT_CSV)
    if not path.exists():
        logger.error("Previous split file not found: %s", path.resolve())
        raise FileNotFoundError(f"Previous split file not found: {path.resolve()}")

    with open(PREVIOUS_SPLIT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_rows_read += 1

            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            classifier_split = parse_required_nonempty_str(
                row.get("classifier_split"),
                "classifier_split",
                row_id,
                logger,
            )

            if None in (grouping, patient_id, classifier_split):
                invalid_rows_skipped += 1
                continue

            if classifier_split not in VALID_SPLITS:
                logger.error("Skipping row %s: invalid classifier_split %r.", row_id, classifier_split)
                invalid_rows_skipped += 1
                continue

            patient_key = (grouping, patient_id)
            if patient_key in assignments and assignments[patient_key] != classifier_split:
                logger.error(
                    "Conflicting prior split assignments for %s/%s: %r vs %r.",
                    grouping,
                    patient_id,
                    assignments[patient_key],
                    classifier_split,
                )
                raise RuntimeError(
                    f"Conflicting prior split assignments for {grouping}/{patient_id}: "
                    f"{assignments[patient_key]!r} vs {classifier_split!r}"
                )

            assignments[patient_key] = classifier_split

    logger.info(
        "Previous split assignments loaded: %d rows read, %d invalid rows skipped, %d unique patient assignments.",
        total_rows_read,
        invalid_rows_skipped,
        len(assignments),
    )
    return assignments


def compute_target_counts(num_patients: int):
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

    return {
        "train": train_count,
        "validation": validation_count,
        "test": test_count,
    }


def assign_new_patients(current_rows, previous_assignments, logger: logging.Logger):
    current_patients = sorted({(row["grouping"], row["patient_id"]) for row in current_rows})
    total_patients = len(current_patients)

    if total_patients < 3:
        logger.error(
            "Cannot maintain valid train/validation/test split: only %d patient units in current labels.",
            total_patients,
        )
        return None

    target_counts = compute_target_counts(total_patients)
    if target_counts is None:
        logger.error(
            "Failed to compute valid target split counts for %d patient units.",
            total_patients,
        )
        return None

    carried_assignments = {}
    split_counts = Counter()

    for patient_key in current_patients:
        if patient_key in previous_assignments:
            split_name = previous_assignments[patient_key]
            carried_assignments[patient_key] = split_name
            split_counts[split_name] += 1

    new_patients = [patient_key for patient_key in current_patients if patient_key not in carried_assignments]

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(new_patients)

    assignments = dict(carried_assignments)

    for patient_key in new_patients:
        deficits = {
            split_name: target_counts[split_name] - split_counts[split_name]
            for split_name in ("train", "validation", "test")
        }

        best_split = max(
            ("train", "validation", "test"),
            key=lambda split_name: (deficits[split_name], -split_counts[split_name], split_name),
        )

        assignments[patient_key] = best_split
        split_counts[best_split] += 1

    if any(split_counts[split_name] < 1 for split_name in ("train", "validation", "test")):
        logger.error(
            "At least one split ended up empty after assignment: train=%d validation=%d test=%d",
            split_counts["train"],
            split_counts["validation"],
            split_counts["test"],
        )
        return None

    logger.info(
        "Assignments complete: carried=%d new=%d total=%d",
        len(carried_assignments),
        len(new_patients),
        len(assignments),
    )
    logger.info(
        "Final patient counts by split: train=%d validation=%d test=%d",
        split_counts["train"],
        split_counts["validation"],
        split_counts["test"],
    )

    return assignments


def write_output(current_rows, assignments):
    output_rows = []

    for row in current_rows:
        patient_key = (row["grouping"], row["patient_id"])
        classifier_split = assignments.get(patient_key)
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


def log_summary(output_rows, logger: logging.Logger):
    patient_sets = defaultdict(set)
    line_counts = Counter()
    label_counts_by_split = defaultdict(Counter)

    for row in output_rows:
        split_name = row["classifier_split"]
        patient_sets[split_name].add((row["grouping"], row["patient_id"]))
        line_counts[split_name] += 1
        label_counts_by_split[split_name][row["final_label"]] += 1

    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info(
        "Patient counts by split: train=%d validation=%d test=%d",
        len(patient_sets["train"]),
        len(patient_sets["validation"]),
        len(patient_sets["test"]),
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
    logger.info("Starting stable update of training split.")

    current_rows = load_current_labels(logger)
    previous_assignments = load_previous_split_assignments(logger)

    if not current_rows:
        write_header_only_output()
        logger.info("No current labeled rows found. Wrote header-only output: %s", Path(OUTPUT_CSV).resolve())
        return

    assignments = assign_new_patients(current_rows, previous_assignments, logger)
    if assignments is None:
        write_header_only_output()
        logger.error("No valid split assignment could be created. Wrote header-only output: %s", Path(OUTPUT_CSV).resolve())
        raise RuntimeError("Failed to create stable updated training split.")

    output_rows = write_output(current_rows, assignments)
    log_summary(output_rows, logger)

    logger.info("Finished stable update of training split.")


if __name__ == "__main__":
    main()
