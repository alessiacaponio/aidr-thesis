import csv
import logging
import sqlite3
from pathlib import Path


DB_PATH = "thesis.db"
TABLE_NAME = "patient_records"

OUTPUT_CSV = "filtered_test_lines.csv"
LOG_FILE = "export_filtered_test_lines.log"

REQUIRED_DATASET_SPLIT = "test"
MIN_AVG_TEXT_CONF = 0.55

OUTPUT_COLUMNS = [
    "grouping",
    "patient_id",
    "source_file",
    "reading_order",
    "textline",
    "average_text_conf",
    "textline_id",
    "block_path",
    "composed_path",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("export_filtered_test_lines")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


def safe_str(value) -> str:
    if value is None:
        return ""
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


def parse_required_float(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error(
            "Skipping row %s: missing required field '%s'.",
            row_id,
            field_name,
        )
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        logger.error(
            "Skipping row %s: invalid float in required field '%s': %r.",
            row_id,
            field_name,
            value,
        )
        return None


def parse_required_nonempty_str(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error(
            "Skipping row %s: missing required field '%s'.",
            row_id,
            field_name,
        )
        return None
    return str(value)


def fetch_rows(db_path: str, table_name: str):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT
                grouping,
                patient_id,
                source_file,
                reading_order,
                textline,
                average_text_conf,
                textline_id,
                block_path,
                composed_path,
                dataset_split
            FROM {table_name}
            """
        )
        return cursor.fetchall()
    finally:
        conn.close()


def main():
    logger = setup_logger()
    logger.info("Starting export of filtered test lines.")

    db_file = Path(DB_PATH)
    if not db_file.exists():
        logger.error("Database file not found: %s", db_file.resolve())
        raise FileNotFoundError(f"Database file not found: {db_file.resolve()}")

    rows = fetch_rows(DB_PATH, TABLE_NAME)

    total_rows_read = 0
    total_rows_retained = 0
    excluded_by_split = 0
    excluded_by_confidence = 0
    skipped_missing_required = 0
    skipped_empty_textline = 0

    retained_rows = []

    for row_index, row in enumerate(rows, start=1):
        total_rows_read += 1

        grouping = parse_required_nonempty_str(row["grouping"], "grouping", row_index, logger)
        if grouping is None:
            skipped_missing_required += 1
            continue

        patient_id = parse_required_nonempty_str(row["patient_id"], "patient_id", row_index, logger)
        if patient_id is None:
            skipped_missing_required += 1
            continue

        reading_order = parse_required_int(row["reading_order"], "reading_order", row_index, logger)
        if reading_order is None:
            skipped_missing_required += 1
            continue

        average_text_conf = parse_required_float(
            row["average_text_conf"],
            "average_text_conf",
            row_index,
            logger,
        )
        if average_text_conf is None:
            skipped_missing_required += 1
            continue

        dataset_split = safe_str(row["dataset_split"])
        if dataset_split != REQUIRED_DATASET_SPLIT:
            excluded_by_split += 1
            continue

        if average_text_conf < MIN_AVG_TEXT_CONF:
            excluded_by_confidence += 1
            continue

        textline = row["textline"]
        if textline is None or str(textline).strip() == "":
            logger.warning(
                "Skipping row %s: textline is missing, empty, or whitespace-only.",
                row_index,
            )
            skipped_empty_textline += 1
            continue

        retained_rows.append(
            {
                "grouping": grouping,
                "patient_id": patient_id,
                "source_file": safe_str(row["source_file"]),
                "reading_order": reading_order,
                "textline": str(textline),
                "average_text_conf": average_text_conf,
                "textline_id": safe_str(row["textline_id"]),
                "block_path": safe_str(row["block_path"]),
                "composed_path": safe_str(row["composed_path"]),
            }
        )
        total_rows_retained += 1

    retained_rows.sort(
        key=lambda r: (
            r["grouping"],
            r["patient_id"],
            r["reading_order"],
        )
    )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(retained_rows)

    logger.info("Finished export.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Total rows read: %d", total_rows_read)
    logger.info("Total rows retained: %d", total_rows_retained)
    logger.info("Excluded by dataset_split: %d", excluded_by_split)
    logger.info("Excluded by confidence threshold: %d", excluded_by_confidence)
    logger.info("Skipped due to missing/invalid required fields: %d", skipped_missing_required)
    logger.info("Skipped due to empty/whitespace-only textline: %d", skipped_empty_textline)


if __name__ == "__main__":
    main()
