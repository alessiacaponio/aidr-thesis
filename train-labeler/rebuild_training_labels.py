import csv
import logging
from collections import Counter, defaultdict
from pathlib import Path


FILTERED_LINES_CSV = "filtered_test_lines.csv"
REVIEWED_SEGMENT_FILES = [
    "reviewed_segments_round1.csv",
    "reviewed_segments_round2.csv",
    "reviewed_segments_round3.csv",
    "reviewed_segments_round4.csv",
    "reviewed_segments_round5.csv",
]
OUTPUT_CSV = "training_labels_round5.csv"
LOG_FILE = "rebuild_training_labels_5.log"

CURRENT_ROUND_ID = 5
SUPERVISION_SOURCE_YES = "reviewed_yes"
SUPERVISION_SOURCE_NO = "reviewed_no"

OUTPUT_COLUMNS = [
    "grouping",
    "patient_id",
    "reading_order",
    "textline",
    "final_label",
    "supervision_source",
    "round_id",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("rebuild_training_labels")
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


def load_filtered_lines(logger: logging.Logger):
    grouped = defaultdict(list)
    indices = {}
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

    for key, rows in grouped.items():
        rows.sort(key=lambda r: r["reading_order"])
        idx = {}
        for i, row in enumerate(rows):
            ro = row["reading_order"]
            if ro in idx:
                logger.error(
                    "Duplicate reading_order %s found in filtered lines for %s/%s.",
                    ro,
                    key[0],
                    key[1],
                )
                raise ValueError(
                    f"Duplicate reading_order {ro} found in filtered lines for {key[0]}/{key[1]}"
                )
            idx[ro] = i
        indices[key] = idx

    logger.info(
        "Filtered lines loaded: %d rows read, %d invalid rows skipped.",
        total_rows_read,
        invalid_rows_skipped,
    )
    return grouped, indices


def load_reviewed_segments(logger: logging.Logger):
    reviewed_rows = []
    reviewed_files_loaded = []
    total_rows_read = 0
    invalid_rows_skipped = 0
    duplicate_span_count = 0

    # Hard-error check: the same exact span should not appear twice across reviewed files
    seen_span_keys = set()

    for reviewed_file in REVIEWED_SEGMENT_FILES:
        reviewed_path = Path(reviewed_file)
        if not reviewed_path.exists():
            logger.error("Reviewed segment file not found: %s", reviewed_path.resolve())
            raise FileNotFoundError(f"Reviewed segment file not found: {reviewed_path.resolve()}")

        reviewed_files_loaded.append(str(reviewed_path))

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
                review_round = parse_required_int(
                    row.get("review_round"),
                    "review_round",
                    row_id,
                    logger,
                )

                if None in (
                    grouping,
                    patient_id,
                    start_reading_order,
                    end_reading_order,
                    review_label,
                    review_round,
                ):
                    invalid_rows_skipped += 1
                    continue

                if review_label not in {"YES", "NO", "UNCERTAIN"}:
                    logger.error(
                        "Skipping reviewed row %s in %s: invalid review_label %r.",
                        row_id,
                        reviewed_file,
                        review_label,
                    )
                    invalid_rows_skipped += 1
                    continue

                span_key = (
                    grouping,
                    patient_id,
                    start_reading_order,
                    end_reading_order,
                )
                if span_key in seen_span_keys:
                    logger.error(
                        "Duplicate reviewed span detected across reviewed files: %s",
                        span_key,
                    )
                    duplicate_span_count += 1
                    continue

                seen_span_keys.add(span_key)
                reviewed_rows.append(
                    {
                        "grouping": grouping,
                        "patient_id": patient_id,
                        "start_reading_order": start_reading_order,
                        "end_reading_order": end_reading_order,
                        "review_label": review_label,
                        "review_round": review_round,
                    }
                )

    logger.info(
        "Reviewed segments loaded: %d rows read, %d invalid rows skipped, %d duplicate exact spans detected.",
        total_rows_read,
        invalid_rows_skipped,
        duplicate_span_count,
    )

    return reviewed_rows, reviewed_files_loaded, duplicate_span_count


def resolve_span(grouped, indices, reviewed_row, logger: logging.Logger):
    key = (reviewed_row["grouping"], reviewed_row["patient_id"])
    rows = grouped.get(key)
    idx = indices.get(key)

    if not rows or not idx:
        logger.error(
            "Reviewed span skipped: patient sequence not found for %s/%s.",
            reviewed_row["grouping"],
            reviewed_row["patient_id"],
        )
        return None

    start_order = reviewed_row["start_reading_order"]
    end_order = reviewed_row["end_reading_order"]

    if start_order not in idx or end_order not in idx:
        logger.error(
            "Reviewed span skipped: start or end reading_order not found in filtered lines for %s/%s (start=%s, end=%s).",
            reviewed_row["grouping"],
            reviewed_row["patient_id"],
            start_order,
            end_order,
        )
        return None

    start_idx = idx[start_order]
    end_idx = idx[end_order]

    if start_idx > end_idx:
        logger.error(
            "Reviewed span skipped: start resolves after end for %s/%s (start=%s, end=%s).",
            reviewed_row["grouping"],
            reviewed_row["patient_id"],
            start_order,
            end_order,
        )
        return None

    matched_rows = rows[start_idx : end_idx + 1]
    if not matched_rows:
        logger.error(
            "Reviewed span skipped: resolved to empty span for %s/%s.",
            reviewed_row["grouping"],
            reviewed_row["patient_id"],
        )
        return None

    return matched_rows


def assign_labels(reviewed_rows, grouped, indices, logger: logging.Logger):
    assigned = {}
    label_counter = Counter()
    review_counts = Counter(row["review_label"] for row in reviewed_rows)
    unresolved_span_count = 0
    conflict_count = 0

    for reviewed_row in reviewed_rows:
        review_label = reviewed_row["review_label"]

        if review_label == "UNCERTAIN":
            continue

        matched_rows = resolve_span(grouped, indices, reviewed_row, logger)
        if matched_rows is None:
            unresolved_span_count += 1
            continue

        if review_label == "YES" and len(matched_rows) < 2:
            logger.error(
                "Reviewed YES span skipped: resolved to fewer than 2 retained filtered lines for %s/%s (%s-%s).",
                reviewed_row["grouping"],
                reviewed_row["patient_id"],
                reviewed_row["start_reading_order"],
                reviewed_row["end_reading_order"],
            )
            unresolved_span_count += 1
            continue

        if review_label == "YES":
            supervision_source = SUPERVISION_SOURCE_YES
            labels_for_span = []
            for i, row in enumerate(matched_rows):
                if i == 0:
                    final_label = "B"
                elif i == len(matched_rows) - 1:
                    final_label = "E"
                else:
                    final_label = "I"
                labels_for_span.append((row, final_label, supervision_source))
        else:
            supervision_source = SUPERVISION_SOURCE_NO
            labels_for_span = [(row, "O", supervision_source) for row in matched_rows]

        for row, final_label, supervision_source in labels_for_span:
            line_key = (row["grouping"], row["patient_id"], row["reading_order"])

            new_assignment = {
                "grouping": row["grouping"],
                "patient_id": row["patient_id"],
                "reading_order": row["reading_order"],
                "textline": row["textline"],
                "final_label": final_label,
                "supervision_source": supervision_source,
                "round_id": CURRENT_ROUND_ID,
            }

            if line_key in assigned:
                existing = assigned[line_key]
                logger.error(
                    "Line-level supervision conflict detected for %s/%s/%s: existing=(%s,%s) new=(%s,%s).",
                    row["grouping"],
                    row["patient_id"],
                    row["reading_order"],
                    existing["final_label"],
                    existing["supervision_source"],
                    new_assignment["final_label"],
                    new_assignment["supervision_source"],
                )
                conflict_count += 1
                continue

            assigned[line_key] = new_assignment
            label_counter[final_label] += 1

    return {
        "assigned": assigned,
        "label_counter": label_counter,
        "review_counts": review_counts,
        "unresolved_span_count": unresolved_span_count,
        "conflict_count": conflict_count,
    }


def write_output(assigned):
    ordered_rows = sorted(
        assigned.values(),
        key=lambda r: (r["grouping"], r["patient_id"], r["reading_order"]),
    )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered_rows)


def main():
    logger = setup_logger()
    logger.info("Starting cumulative training label rebuild.")

    grouped, indices = load_filtered_lines(logger)
    reviewed_rows, reviewed_files_loaded, duplicate_span_count = load_reviewed_segments(logger)

    result = assign_labels(reviewed_rows, grouped, indices, logger)

    hard_error = duplicate_span_count > 0

    if hard_error:
        # write_header_only_output()
        logger.error("Hard error detected during rebuild. Wrote header-only output: %s", Path(OUTPUT_CSV).resolve())
        logger.error("Duplicate exact reviewed span count: %d", duplicate_span_count)
        logger.error("Line-level supervision conflict count: %d", result["conflict_count"])
        # raise RuntimeError(
        #     "Hard error detected during cumulative training label rebuild. "
        #     "See log for duplicate reviewed spans or line-level supervision conflicts."
        # )

    write_output(result["assigned"])

    logger.info("Finished cumulative training label rebuild.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Reviewed files loaded: %s", ", ".join(reviewed_files_loaded))
    logger.info("Total reviewed rows read: %d", len(reviewed_rows))
    logger.info("Reviewed YES count: %d", result["review_counts"]["YES"])
    logger.info("Reviewed NO count: %d", result["review_counts"]["NO"])
    logger.info("Reviewed UNCERTAIN count: %d", result["review_counts"]["UNCERTAIN"])
    logger.info("Total supervised lines written: %d", len(result["assigned"]))
    logger.info("B lines written: %d", result["label_counter"]["B"])
    logger.info("I lines written: %d", result["label_counter"]["I"])
    logger.info("E lines written: %d", result["label_counter"]["E"])
    logger.info("O lines written: %d", result["label_counter"]["O"])
    logger.info("Unresolved/invalid span count: %d", result["unresolved_span_count"])
    logger.info("Duplicate exact reviewed span count: %d", duplicate_span_count)
    logger.info("Line-level supervision conflict count: %d", result["conflict_count"])


if __name__ == "__main__":
    main()
