import csv
import logging
from collections import Counter, defaultdict
from pathlib import Path


FILTERED_LINES_CSV = "filtered_test_lines.csv"
REVIEWED_SEGMENTS_CSV = "reviewed_segments_round1.csv"
OUTPUT_CSV = "training_labels_round1.csv"
LOG_FILE = "build_training_labels.log"

ROUND_ID = 1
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
    logger = logging.getLogger("build_training_labels")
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
                    "Skipping filtered line row %s: missing, empty, or whitespace-only textline.",
                    row_id,
                )
                invalid_rows_skipped += 1
                continue

            grouped[(grouping, patient_id)].append(
                {
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "reading_order": reading_order,
                    "textline": str(textline),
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
    invalid_rows_skipped = 0
    duplicate_candidate_ids = set()

    input_path = Path(REVIEWED_SEGMENTS_CSV)
    if not input_path.exists():
        logger.error("Reviewed segments file not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Reviewed segments file not found: {input_path.resolve()}")

    raw_rows = []
    with open(REVIEWED_SEGMENTS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            candidate_id = parse_required_int(row.get("candidate_id"), "candidate_id", row_id, logger)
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

            if None in (
                candidate_id,
                grouping,
                patient_id,
                start_reading_order,
                end_reading_order,
                review_label,
            ):
                invalid_rows_skipped += 1
                continue

            if review_label not in {"YES", "NO", "UNCERTAIN"}:
                logger.error(
                    "Skipping reviewed row %s: invalid review_label %r.",
                    row_id,
                    review_label,
                )
                invalid_rows_skipped += 1
                continue

            raw_rows.append(
                {
                    "candidate_id": candidate_id,
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "start_reading_order": start_reading_order,
                    "end_reading_order": end_reading_order,
                    "review_label": review_label,
                }
            )

    candidate_counts = Counter(row["candidate_id"] for row in raw_rows)
    duplicate_candidate_ids = {cid for cid, count in candidate_counts.items() if count > 1}

    for candidate_id in sorted(duplicate_candidate_ids):
        logger.error(
            "Duplicate candidate_id found in reviewed segments file: %s. All rows with this candidate_id will be skipped.",
            candidate_id,
        )

    seen_spans = set()
    for row in raw_rows:
        if row["candidate_id"] in duplicate_candidate_ids:
            continue

        span_key = (
            row["grouping"],
            row["patient_id"],
            row["start_reading_order"],
            row["end_reading_order"],
            row["review_label"],
        )
        if span_key in seen_spans:
            logger.error(
                "Duplicate reviewed span found and skipped: %s",
                span_key,
            )
            invalid_rows_skipped += 1
            continue
        seen_spans.add(span_key)
        reviewed_rows.append(row)

    logger.info(
        "Reviewed segments loaded: %d valid rows, %d invalid rows skipped, %d duplicate candidate_ids skipped.",
        len(reviewed_rows),
        invalid_rows_skipped,
        len(duplicate_candidate_ids),
    )
    return reviewed_rows


def resolve_span(grouped, indices, reviewed_row, logger: logging.Logger):
    key = (reviewed_row["grouping"], reviewed_row["patient_id"])
    rows = grouped.get(key)
    idx = indices.get(key)

    if not rows or not idx:
        logger.error(
            "Reviewed segment candidate_id=%s skipped: patient sequence not found for %s/%s.",
            reviewed_row["candidate_id"],
            reviewed_row["grouping"],
            reviewed_row["patient_id"],
        )
        return None

    start_order = reviewed_row["start_reading_order"]
    end_order = reviewed_row["end_reading_order"]

    if start_order not in idx or end_order not in idx:
        logger.error(
            "Reviewed segment candidate_id=%s skipped: start or end reading_order not found in filtered lines for %s/%s (start=%s, end=%s).",
            reviewed_row["candidate_id"],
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
            "Reviewed segment candidate_id=%s skipped: start_reading_order resolves after end_reading_order.",
            reviewed_row["candidate_id"],
        )
        return None

    matched_rows = rows[start_idx : end_idx + 1]
    if not matched_rows:
        logger.error(
            "Reviewed segment candidate_id=%s skipped: resolved to empty span.",
            reviewed_row["candidate_id"],
        )
        return None

    return matched_rows


def assign_labels(reviewed_rows, grouped, indices, logger: logging.Logger):
    assigned = {}
    label_counter = Counter()
    unresolved_span_count = 0
    conflict_count = 0

    review_counts = Counter(row["review_label"] for row in reviewed_rows)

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
                "Reviewed YES segment candidate_id=%s skipped: resolved to fewer than 2 retained filtered lines.",
                reviewed_row["candidate_id"],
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
        else:  # NO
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
                "round_id": ROUND_ID,
            }

            if line_key in assigned:
                existing = assigned[line_key]
                if (
                    existing["final_label"] != new_assignment["final_label"]
                    or existing["supervision_source"] != new_assignment["supervision_source"]
                ):
                    logger.error(
                        "Conflict detected for line %s/%s/%s: existing=(%s,%s) new=(%s,%s).",
                        row["grouping"],
                        row["patient_id"],
                        row["reading_order"],
                        existing["final_label"],
                        existing["supervision_source"],
                        new_assignment["final_label"],
                        new_assignment["supervision_source"],
                    )
                    conflict_count += 1
                else:
                    logger.error(
                        "Duplicate assignment detected for line %s/%s/%s.",
                        row["grouping"],
                        row["patient_id"],
                        row["reading_order"],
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
    logger.info("Starting training label build.")

    grouped, indices = load_filtered_lines(logger)
    reviewed_rows = load_reviewed_segments(logger)

    result = assign_labels(reviewed_rows, grouped, indices, logger)

    if result["conflict_count"] > 0:
        logger.error(
            "Hard error: %d supervision conflicts detected. Output will still be written with only non-conflicting lines.",
            result["conflict_count"],
        )

    write_output(result["assigned"])

    logger.info("Finished training label build.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Total reviewed rows read: %d", len(reviewed_rows))
    logger.info("Reviewed YES count: %d", result["review_counts"]["YES"])
    logger.info("Reviewed NO count: %d", result["review_counts"]["NO"])
    logger.info("Reviewed UNCERTAIN count: %d", result["review_counts"]["UNCERTAIN"])
    logger.info("Total supervised lines written: %d", len(result["assigned"]))
    logger.info("B lines written: %d", result["label_counter"]["B"])
    logger.info("I lines written: %d", result["label_counter"]["I"])
    logger.info("E lines written: %d", result["label_counter"]["E"])
    logger.info("O lines written: %d", result["label_counter"]["O"])
    logger.info("Conflict count: %d", result["conflict_count"])
    logger.info("Unresolved/invalid span count: %d", result["unresolved_span_count"])


if __name__ == "__main__":
    main()
