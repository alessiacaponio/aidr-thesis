import csv
import logging
import re
from collections import defaultdict
from pathlib import Path


INPUT_CSV = "filtered_test_lines.csv"
OUTPUT_CSV = "bootstrap_candidate_segments_round1.csv"
LOG_FILE = "generate_bootstrap_candidates_round1.log"

ROUND_ID = 1
SOURCE_LABEL = "regex_bootstrap"

OUTPUT_COLUMNS = [
    "candidate_id",
    "grouping",
    "patient_id",
    "start_reading_order",
    "end_reading_order",
    "line_count",
    "source",
    "round_id",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("generate_bootstrap_candidates_round1")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


def tolerant_epikrise_pattern() -> str:
    # epikrise with tiny OCR tolerance around i/l/1 and s/5
    return r"ep[i1l]kr[i1l][s5]e"


def tolerant_hilsen_pattern() -> str:
    # hilsen / helsing with tiny OCR tolerance around i/l/1 and s/5
    hilsen = r"h[i1l]l[s5]en"
    helsing = r"hel[s5][i1l]ng"
    return rf"(?:{hilsen}|{helsing})"


START_RE = re.compile(
    rf"^{tolerant_epikrise_pattern()}[\s:;,\-–—._]*$",
    re.IGNORECASE,
)

END_RE = re.compile(
    rf"^(?:(?:med)\s+)?(?:(?:vennlig)\s+)?{tolerant_hilsen_pattern()}\b.*$",
    re.IGNORECASE,
)


def normalize_for_matching(text: str) -> str:
    """
    Light normalization only for regex matching:
    - lowercase
    - strip surrounding whitespace
    - collapse internal whitespace
    - remove simple leading punctuation noise
    """
    normalized = text.lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"^[\s\W_]+", "", normalized, flags=re.UNICODE)
    return normalized.strip()


def matches_start(text: str) -> bool:
    return bool(START_RE.match(normalize_for_matching(text)))


def matches_end(text: str) -> bool:
    return bool(END_RE.match(normalize_for_matching(text)))


def parse_required_nonempty_str(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error(
            "Skipping input row %s: missing required field '%s'.",
            row_id,
            field_name,
        )
        return None
    return str(value)


def parse_required_int(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error(
            "Skipping input row %s: missing required field '%s'.",
            row_id,
            field_name,
        )
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.error(
            "Skipping input row %s: invalid integer in required field '%s': %r.",
            row_id,
            field_name,
            value,
        )
        return None


def load_and_group_rows(logger: logging.Logger):
    grouped = defaultdict(list)
    total_rows_read = 0
    invalid_rows_skipped = 0
    empty_textline_skipped = 0

    input_path = Path(INPUT_CSV)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Input file not found: {input_path.resolve()}")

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
                logger.warning(
                    "Skipping input row %s: textline is missing, empty, or whitespace-only.",
                    row_id,
                )
                empty_textline_skipped += 1
                continue

            grouped[(grouping, patient_id)].append(
                {
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "reading_order": reading_order,
                    "textline": str(textline),
                }
            )

    for key in grouped:
        grouped[key].sort(key=lambda r: r["reading_order"])

    return grouped, total_rows_read, invalid_rows_skipped, empty_textline_skipped


def scan_candidates(grouped, logger: logging.Logger):
    candidates = []

    patients_scanned = 0
    total_lines_scanned = 0
    start_matches_found = 0
    completed_candidates = 0
    open_ended_spans_discarded = 0
    overlaps_detected = 0

    for (grouping, patient_id), rows in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        patients_scanned += 1
        total_lines_scanned += len(rows)

        collecting = False
        start_order = None
        current_rows = []
        last_emitted_end = None

        for row in rows:
            text = row["textline"]
            order = row["reading_order"]

            if not collecting:
                if matches_start(text):
                    start_matches_found += 1
                    collecting = True
                    start_order = order
                    current_rows = [row]
                continue

            current_rows.append(row)

            if matches_end(text):
                end_order = order
                line_count = len(current_rows)

                if last_emitted_end is not None and start_order <= last_emitted_end:
                    overlaps_detected += 1
                    logger.error(
                        "Overlap detected for %s/%s: start=%s end=%s last_emitted_end=%s. Candidate skipped.",
                        grouping,
                        patient_id,
                        start_order,
                        end_order,
                        last_emitted_end,
                    )
                else:
                    candidates.append(
                        {
                            "grouping": grouping,
                            "patient_id": patient_id,
                            "start_reading_order": start_order,
                            "end_reading_order": end_order,
                            "line_count": line_count,
                        }
                    )
                    completed_candidates += 1
                    last_emitted_end = end_order

                collecting = False
                start_order = None
                current_rows = []

        if collecting:
            open_ended_spans_discarded += 1
            logger.info(
                "Discarded open-ended span for %s/%s starting at reading_order=%s (no valid end found).",
                grouping,
                patient_id,
                start_order,
            )

    return {
        "candidates": candidates,
        "patients_scanned": patients_scanned,
        "total_lines_scanned": total_lines_scanned,
        "start_matches_found": start_matches_found,
        "completed_candidates": completed_candidates,
        "open_ended_spans_discarded": open_ended_spans_discarded,
        "overlaps_detected": overlaps_detected,
    }


def write_candidates(candidates):
    ordered = sorted(
        candidates,
        key=lambda r: (
            r["grouping"],
            r["patient_id"],
            r["start_reading_order"],
        ),
    )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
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


def main():
    logger = setup_logger()
    logger.info("Starting round-1 bootstrap candidate generation.")

    grouped, total_rows_read, invalid_rows_skipped, empty_textline_skipped = load_and_group_rows(logger)

    scan_result = scan_candidates(grouped, logger)
    write_candidates(scan_result["candidates"])

    logger.info("Finished bootstrap candidate generation.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Total input rows read: %d", total_rows_read)
    logger.info("Invalid input rows skipped: %d", invalid_rows_skipped)
    logger.info("Empty/whitespace textline rows skipped: %d", empty_textline_skipped)
    logger.info("Total patients scanned: %d", scan_result["patients_scanned"])
    logger.info("Total lines scanned: %d", scan_result["total_lines_scanned"])
    logger.info("Total start matches found: %d", scan_result["start_matches_found"])
    logger.info("Total completed candidates emitted: %d", scan_result["completed_candidates"])
    logger.info("Total open-ended spans discarded: %d", scan_result["open_ended_spans_discarded"])
    logger.info("Total overlaps detected: %d", scan_result["overlaps_detected"])


if __name__ == "__main__":
    main()
