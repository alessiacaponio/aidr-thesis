import csv
import logging
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from collections import defaultdict


FILTERED_LINES_CSV = "filtered_test_lines.csv"
CONFIRMED_YES_CSV = "confirmed_yes_segments.csv"

OUTPUT_DB = "patient_records.db"
LOG_FILE = "build_patient_records_from_confirmed_yes.log"

FIRST_N_LINES = 10

KEYWORD_PRIORITY = [
    "dikt",
    "skr",
    "innl",
]

OCR_REPLACEMENTS = {
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
}

DATE_TOKEN_RE = re.compile(
    r"""
    (?<!\d)
    (
        [0-3OIl1]?\d
        \s*[./]\s*
        [0-1OIl]?\d
        \s*[./]\s*
        \d{2,4}
        |
        \d{6,8}
    )
    (?!\d)
    """,
    re.VERBOSE,
)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("build_patient_records_from_confirmed_yes")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    logger.addHandler(fh)
    return logger


def parse_required_nonempty_str(value, field_name, row_id, logger):
    if value is None or str(value).strip() == "":
        logger.error("Skipping row %s: missing required field '%s'.", row_id, field_name)
        return None
    return str(value)


def parse_required_int(value, field_name, row_id, logger):
    if value is None or str(value).strip() == "":
        logger.error("Skipping row %s: missing required field '%s'.", row_id, field_name)
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        logger.error("Skipping row %s: invalid integer in field '%s': %r.", row_id, field_name, value)
        return None


def parse_required_float(value, field_name, row_id, logger):
    if value is None or str(value).strip() == "":
        logger.error("Skipping row %s: missing required field '%s'.", row_id, field_name)
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.error("Skipping row %s: invalid float in field '%s': %r.", row_id, field_name, value)
        return None


def load_filtered_lines(logger):
    grouped = defaultdict(list)

    path = Path(FILTERED_LINES_CSV)
    if not path.exists():
        raise FileNotFoundError(f"Filtered lines file not found: {path.resolve()}")

    with open(FILTERED_LINES_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            textline = parse_required_nonempty_str(row.get("textline"), "textline", row_id, logger)
            average_text_conf = parse_required_float(row.get("average_text_conf"), "average_text_conf", row_id, logger)
            textline_id = parse_required_nonempty_str(row.get("textline_id"), "textline_id", row_id, logger)
            block_path = parse_required_nonempty_str(row.get("block_path"), "block_path", row_id, logger)
            composed_path = parse_required_nonempty_str(row.get("composed_path"), "composed_path", row_id, logger)
            reading_order = parse_required_int(row.get("reading_order"), "reading_order", row_id, logger)
            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            source_file = parse_required_nonempty_str(row.get("source_file"), "source_file", row_id, logger)
            dataset_split = "test"

            if None in (
                textline,
                average_text_conf,
                textline_id,
                block_path,
                composed_path,
                reading_order,
                grouping,
                patient_id,
                source_file,
                dataset_split,
            ):
                continue

            grouped[(grouping, patient_id)].append(
                {
                    "textline": textline,
                    "average_text_conf": average_text_conf,
                    "textline_id": textline_id,
                    "block_path": block_path,
                    "composed_path": composed_path,
                    "reading_order": reading_order,
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "source_file": source_file,
                    "dataset_split": dataset_split,
                }
            )

    for key, rows in grouped.items():
        rows.sort(key=lambda r: r["reading_order"])

        seen_orders = set()
        for row in rows:
            ro = row["reading_order"]
            if ro in seen_orders:
                raise ValueError(f"Duplicate reading_order {ro} for {key[0]}/{key[1]}")
            seen_orders.add(ro)

    return grouped


def load_confirmed_yes_segments(logger):
    grouped = defaultdict(list)

    path = Path(CONFIRMED_YES_CSV)
    if not path.exists():
        raise FileNotFoundError(f"Confirmed yes file not found: {path.resolve()}")

    with open(CONFIRMED_YES_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            yes_id = parse_required_int(row.get("yes_id"), "yes_id", row_id, logger)
            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            start_ro = parse_required_int(row.get("start_reading_order"), "start_reading_order", row_id, logger)
            end_ro = parse_required_int(row.get("end_reading_order"), "end_reading_order", row_id, logger)

            if None in (yes_id, grouping, patient_id, start_ro, end_ro):
                continue

            if start_ro > end_ro:
                logger.error(
                    "Skipping yes_id=%s because start_reading_order > end_reading_order.",
                    yes_id,
                )
                continue

            grouped[(grouping, patient_id)].append(
                {
                    "yes_id": yes_id,
                    "start_reading_order": start_ro,
                    "end_reading_order": end_ro,
                }
            )

    for key, rows in grouped.items():
        rows.sort(key=lambda x: (x["start_reading_order"], x["end_reading_order"]))

    return grouped


def normalize_ocr_date(date_str):
    normalized = date_str.strip()

    for k, v in OCR_REPLACEMENTS.items():
        normalized = normalized.replace(k, v)

    normalized = normalized.replace("/", ".")
    normalized = re.sub(r"\s*", "", normalized)

    if "." not in normalized and len(normalized) in (6, 8):
        normalized = f"{normalized[:2]}.{normalized[2:4]}.{normalized[4:]}"

    return normalized


def is_parsable_normalized_date(date_str):
    if not date_str:
        return False

    parts = date_str.split(".")
    if len(parts) != 3:
        return False

    if not all(part.isdigit() for part in parts):
        return False

    try:
        day = int(parts[0])
        month = int(parts[1])
        year = int(parts[2])

        if year < 100:
            year = 1900 + year if year >= 27 else 2000 + year

        datetime(year, month, day)
        return True
    except Exception:
        return False


def find_date_candidates(text):
    normalized_text = text

    for k, v in OCR_REPLACEMENTS.items():
        normalized_text = normalized_text.replace(k, v)

    normalized_text = re.sub(r"\s*([./])\s*", r"\1", normalized_text)
    normalized_text = re.sub(r"\s*-\s*", "-", normalized_text)

    if "-" in normalized_text:
        parts = [p.strip() for p in normalized_text.split("-") if p.strip()]
        search_parts = list(reversed(parts))
    else:
        search_parts = [normalized_text]

    candidates = []
    for part in search_parts:
        for match in DATE_TOKEN_RE.finditer(part):
            candidates.append(match.group(1))

    return candidates


def extract_epikrise_date(segment_rows, logger, grouping, patient_id, start_ro, end_ro):
    search_rows = segment_rows[:FIRST_N_LINES]

    for keyword in KEYWORD_PRIORITY:
        for i, row in enumerate(search_rows):
            if keyword not in row["textline"].lower():
                continue

            next_row = search_rows[i + 1] if i + 1 < len(search_rows) else None
            candidate_rows = [row] + ([next_row] if next_row is not None else [])

            for candidate_row in candidate_rows:
                raw_candidates = find_date_candidates(candidate_row["textline"])

                for raw_date in raw_candidates:
                    normalized = normalize_ocr_date(raw_date)

                    if is_parsable_normalized_date(normalized):
                        return normalized

                    logger.error(
                        "Date candidate not parsable for %s/%s %s-%s | keyword=%s | raw=%r | normalized=%r",
                        grouping,
                        patient_id,
                        start_ro,
                        end_ro,
                        keyword,
                        raw_date,
                        normalized,
                    )

    logger.error(
        "Date not found for %s/%s %s-%s",
        grouping,
        patient_id,
        start_ro,
        end_ro,
    )
    return None


def create_db(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS patient_records (
            textline TEXT,
            average_text_conf REAL,
            textline_id TEXT,
            block_path TEXT,
            composed_path TEXT,
            reading_order INTEGER,
            grouping TEXT,
            patient_id TEXT,
            source_file TEXT,
            is_epikrise_block INTEGER,
            epikrise_block_id INTEGER,
            epikrise_date TEXT,
            dataset_split TEXT
        )
        """
    )
    conn.commit()


def main():
    logger = setup_logger()

    filtered_by_patient = load_filtered_lines(logger)
    yes_by_patient = load_confirmed_yes_segments(logger)

    output_path = Path(OUTPUT_DB)
    if output_path.exists():
        output_path.unlink()

    conn = sqlite3.connect(OUTPUT_DB)
    create_db(conn)

    insert_sql = """
        INSERT INTO patient_records (
            textline,
            average_text_conf,
            textline_id,
            block_path,
            composed_path,
            reading_order,
            grouping,
            patient_id,
            source_file,
            is_epikrise_block,
            epikrise_block_id,
            epikrise_date,
            dataset_split
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    inserted_rows = 0
    processed_yes_segments = 0

    for key in sorted(filtered_by_patient.keys(), key=lambda x: (x[0], x[1])):
        rows = filtered_by_patient[key]
        yes_segments = yes_by_patient.get(key, [])

        segment_assignments = []
        for block_id, seg in enumerate(yes_segments, start=1):
            segment_rows = [
                row for row in rows
                if seg["start_reading_order"] <= row["reading_order"] <= seg["end_reading_order"]
            ]

            epikrise_date = None
            if segment_rows:
                epikrise_date = extract_epikrise_date(
                    segment_rows,
                    logger,
                    key[0],
                    key[1],
                    seg["start_reading_order"],
                    seg["end_reading_order"],
                )

            segment_assignments.append(
                {
                    "start_reading_order": seg["start_reading_order"],
                    "end_reading_order": seg["end_reading_order"],
                    "epikrise_block_id": block_id,
                    "epikrise_date": epikrise_date,
                }
            )
            processed_yes_segments += 1

        for row in rows:
            matched_segment = None
            for seg in segment_assignments:
                if seg["start_reading_order"] <= row["reading_order"] <= seg["end_reading_order"]:
                    matched_segment = seg
                    break

            if matched_segment is None:
                is_epikrise_block = 0
                epikrise_block_id = None
                epikrise_date = None
            else:
                is_epikrise_block = 1
                epikrise_block_id = matched_segment["epikrise_block_id"]
                epikrise_date = matched_segment["epikrise_date"]

            conn.execute(
                insert_sql,
                (
                    row["textline"],
                    row["average_text_conf"],
                    row["textline_id"],
                    row["block_path"],
                    row["composed_path"],
                    row["reading_order"],
                    row["grouping"],
                    row["patient_id"],
                    row["source_file"],
                    is_epikrise_block,
                    epikrise_block_id,
                    epikrise_date,
                    row["dataset_split"],
                ),
            )
            inserted_rows += 1

    conn.commit()
    conn.close()

    logger.info("Finished building DB.")
    logger.info("Output DB: %s", output_path.resolve())
    logger.info("Total rows inserted: %d", inserted_rows)
    logger.info("Total confirmed yes segments processed: %d", processed_yes_segments)


if __name__ == "__main__":
    main()
