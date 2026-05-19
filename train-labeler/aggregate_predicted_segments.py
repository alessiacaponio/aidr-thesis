import csv
import logging
from collections import Counter, defaultdict
from pathlib import Path


PREDICTION_INPUT_CSV = "decoded_line_labels_round6.csv"
CANDIDATE_OUTPUT_CSV = "candidate_segments_round6.csv"
MALFORMED_OUTPUT_CSV = "malformed_predictions_round6.csv"
LOG_FILE = "aggregate_predicted_segments_5.log"

SOURCE_LABEL = "model_prediction_5"
ROUND_ID = 6

VALID_LABELS = {"B", "I", "E", "O"}

CANDIDATE_COLUMNS = [
    "candidate_id",
    "grouping",
    "patient_id",
    "start_reading_order",
    "end_reading_order",
    "line_count",
    "source",
    "round_id",
]

MALFORMED_COLUMNS = [
    "grouping",
    "patient_id",
    "region_id",
    "start_reading_order",
    "end_reading_order",
    "malformed_type",
    "predicted_label_sequence",
    "textlines",
    "round_id",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("aggregate_predicted_segments")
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


def load_prediction_rows(logger: logging.Logger):
    grouped = defaultdict(list)
    total_rows_read = 0
    invalid_rows_skipped = 0

    input_path = Path(PREDICTION_INPUT_CSV)
    if not input_path.exists():
        logger.error("Prediction input file not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Prediction input file not found: {input_path.resolve()}")

    with open(PREDICTION_INPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_rows_read += 1

            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            reading_order = parse_required_int(row.get("reading_order"), "reading_order", row_id, logger)
            textline = parse_required_nonempty_str(row.get("textline"), "textline", row_id, logger)
            predicted_label = parse_required_nonempty_str(row.get("predicted_label"), "predicted_label", row_id, logger)
            region_id = parse_required_int(row.get("region_id"), "region_id", row_id, logger)

            if None in (grouping, patient_id, reading_order, textline, predicted_label, region_id):
                invalid_rows_skipped += 1
                continue

            if predicted_label not in VALID_LABELS:
                logger.error(
                    "Skipping row %s: invalid predicted_label %r.",
                    row_id,
                    predicted_label,
                )
                invalid_rows_skipped += 1
                continue

            key = (grouping, patient_id, region_id)
            grouped[key].append(
                {
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "region_id": region_id,
                    "reading_order": reading_order,
                    "textline": textline,
                    "predicted_label": predicted_label,
                }
            )

    for key, rows in grouped.items():
        rows.sort(key=lambda r: r["reading_order"])

        seen_orders = set()
        for row in rows:
            ro = row["reading_order"]
            if ro in seen_orders:
                logger.error(
                    "Duplicate reading_order %s found in prediction rows for %s/%s region %s.",
                    ro,
                    key[0],
                    key[1],
                    key[2],
                )
                raise ValueError(
                    f"Duplicate reading_order {ro} found for {key[0]}/{key[1]} region {key[2]}"
                )
            seen_orders.add(ro)

    logger.info(
        "Prediction rows loaded: %d rows read, %d invalid rows skipped.",
        total_rows_read,
        invalid_rows_skipped,
    )
    return grouped


def serialize_sequence(rows):
    return " ".join(row["predicted_label"] for row in rows)


def serialize_textlines(rows):
    return " ||| ".join(f"{row['reading_order']}: {row['textline']}" for row in rows)


def log_malformed(malformed_rows, rows, malformed_type):
    malformed_rows.append(
        {
            "grouping": rows[0]["grouping"],
            "patient_id": rows[0]["patient_id"],
            "region_id": rows[0]["region_id"],
            "start_reading_order": rows[0]["reading_order"],
            "end_reading_order": rows[-1]["reading_order"],
            "malformed_type": malformed_type,
            "predicted_label_sequence": serialize_sequence(rows),
            "textlines": serialize_textlines(rows),
            "round_id": ROUND_ID,
        }
    )


def scan_region(rows, candidates, malformed_rows, malformed_counter):
    i = 0
    n = len(rows)

    while i < n:
        label = rows[i]["predicted_label"]

        if label == "O":
            i += 1
            continue

        if label == "I":
            log_malformed(malformed_rows, [rows[i]], "I_without_B")
            malformed_counter["I_without_B"] += 1
            i += 1
            continue

        if label == "E":
            log_malformed(malformed_rows, [rows[i]], "E_without_B")
            malformed_counter["E_without_B"] += 1
            i += 1
            continue

        if label == "B":
            start_idx = i

            if i + 1 >= n:
                log_malformed(malformed_rows, [rows[i]], "B_at_end_of_region")
                malformed_counter["B_at_end_of_region"] += 1
                i += 1
                continue

            next_label = rows[i + 1]["predicted_label"]

            if next_label == "E":
                log_malformed(malformed_rows, rows[i : i + 2], "B_followed_directly_by_E")
                malformed_counter["B_followed_directly_by_E"] += 1
                i += 2
                continue

            if next_label == "O":
                log_malformed(malformed_rows, rows[i : i + 2], "B_not_closed_before_O")
                malformed_counter["B_not_closed_before_O"] += 1
                i += 1
                continue

            if next_label == "B":
                log_malformed(malformed_rows, rows[i : i + 2], "B_not_closed_before_new_B")
                malformed_counter["B_not_closed_before_new_B"] += 1
                i += 1
                continue

            if next_label != "I":
                log_malformed(malformed_rows, rows[i : i + 2], "B_without_valid_followup")
                malformed_counter["B_without_valid_followup"] += 1
                i += 1
                continue

            j = i + 1
            while j < n and rows[j]["predicted_label"] == "I":
                j += 1

            if j >= n:
                log_malformed(malformed_rows, rows[start_idx:n], "B_not_closed_end_of_region")
                malformed_counter["B_not_closed_end_of_region"] += 1
                i = n
                continue

            closing_label = rows[j]["predicted_label"]

            if closing_label == "E":
                span_rows = rows[start_idx : j + 1]
                candidates.append(
                    {
                        "grouping": span_rows[0]["grouping"],
                        "patient_id": span_rows[0]["patient_id"],
                        "start_reading_order": span_rows[0]["reading_order"],
                        "end_reading_order": span_rows[-1]["reading_order"],
                        "line_count": len(span_rows),
                    }
                )
                i = j + 1
                continue

            if closing_label == "O":
                log_malformed(malformed_rows, rows[start_idx : j + 1], "B_I_not_closed_before_O")
                malformed_counter["B_I_not_closed_before_O"] += 1
                i = j
                continue

            if closing_label == "B":
                log_malformed(malformed_rows, rows[start_idx : j + 1], "B_I_not_closed_before_new_B")
                malformed_counter["B_I_not_closed_before_new_B"] += 1
                i = j
                continue

            log_malformed(malformed_rows, rows[start_idx : j + 1], "B_I_not_closed_unknown")
            malformed_counter["B_I_not_closed_unknown"] += 1
            i = j
            continue


def write_candidates(candidates):
    ordered = sorted(
        candidates,
        key=lambda r: (
            r["grouping"],
            r["patient_id"],
            r["start_reading_order"],
        ),
    )

    with open(CANDIDATE_OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CANDIDATE_COLUMNS)
        writer.writeheader()

        for candidate_id, row in enumerate(ordered, start=1):
            writer.writerow(
                {
                    "candidate_id": candidate_id,
                    "grouping": row["grouping"],
                    "patient_id": row["patient_id"],
                    "start_reading_order": row["start_reading_order"],
                    "end_reading_order": row["end_reading_order"],
                    "line_count": row["line_count"],
                    "source": SOURCE_LABEL,
                    "round_id": ROUND_ID,
                }
            )

    return ordered


def write_malformed(malformed_rows):
    ordered = sorted(
        malformed_rows,
        key=lambda r: (
            r["grouping"],
            r["patient_id"],
            r["region_id"],
            r["start_reading_order"],
            r["end_reading_order"],
        ),
    )

    with open(MALFORMED_OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MALFORMED_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered)

    return ordered


def main():
    logger = setup_logger()
    logger.info("Starting aggregation of predicted line labels into candidate segments.")

    grouped = load_prediction_rows(logger)

    total_regions_scanned = 0
    candidates = []
    malformed_rows = []
    malformed_counter = Counter()

    for key in sorted(grouped.keys(), key=lambda x: (x[0], x[1], x[2])):
        total_regions_scanned += 1
        scan_region(
            grouped[key],
            candidates,
            malformed_rows,
            malformed_counter,
        )

    ordered_candidates = write_candidates(candidates)
    ordered_malformed = write_malformed(malformed_rows)

    logger.info("Finished aggregation.")
    logger.info("Candidate output CSV: %s", Path(CANDIDATE_OUTPUT_CSV).resolve())
    logger.info("Malformed output CSV: %s", Path(MALFORMED_OUTPUT_CSV).resolve())
    logger.info("Total predicted lines read: %d", sum(len(rows) for rows in grouped.values()))
    logger.info("Total regions scanned: %d", total_regions_scanned)
    logger.info("Total valid candidates emitted: %d", len(ordered_candidates))
    logger.info("Total malformed cases logged: %d", len(ordered_malformed))

    for malformed_type in sorted(malformed_counter.keys()):
        logger.info("Malformed count [%s]: %d", malformed_type, malformed_counter[malformed_type])


if __name__ == "__main__":
    main()
