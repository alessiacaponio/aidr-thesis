import csv
import logging
import re
from datetime import datetime
from pathlib import Path
from collections import defaultdict


FILTERED_LINES_CSV = "filtered_test_lines.csv"
CONFIRMED_YES_CSV = "confirmed_yes_segments.csv"

OUTPUT_CSV = "epikrise_dates_debug.csv"
LOG_FILE = "extract_epikrise_dates_debug.log"

FIRST_N_LINES = 10

KEYWORD_PRIORITY = [
    "dikt",
    "skr",
    "innl",
]

OUTPUT_COLUMNS = [
    "yes_id",
    "grouping",
    "patient_id",
    "start_reading_order",
    "end_reading_order",
    "matched_keyword",
    "matched_line_reading_order",
    "matched_line_text",
    "next_line_reading_order",
    "next_line_text",
    "extracted_date_raw",
    "normalized_date_string",
    "is_parsable",
    "date_status",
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
    logger = logging.getLogger("extract_epikrise_dates_debug")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    logger.addHandler(fh)
    return logger


def clean_csv_text(value):
    if value is None:
        return ""
    return str(value).replace("\r", " ").replace("\n", " ").strip()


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


def validate_output_row(row):
    if row["is_parsable"] not in {"0", "1"}:
        raise ValueError(f"Invalid is_parsable value: {row['is_parsable']!r}")
    if row["date_status"] == "":
        raise ValueError("date_status is empty")


def load_filtered_lines(logger):
    grouped = defaultdict(list)
    indices = {}

    path = Path(FILTERED_LINES_CSV)
    if not path.exists():
        raise FileNotFoundError(f"Filtered lines file not found: {path.resolve()}")

    with open(FILTERED_LINES_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            reading_order = parse_required_int(row.get("reading_order"), "reading_order", row_id, logger)
            textline = parse_required_nonempty_str(row.get("textline"), "textline", row_id, logger)

            if None in (grouping, patient_id, reading_order, textline):
                continue

            grouped[(grouping, patient_id)].append(
                {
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
                raise ValueError(f"Duplicate reading_order {ro} for {key[0]}/{key[1]}")
            idx[ro] = i
        indices[key] = idx

    return grouped, indices


def load_confirmed_yes_segments(logger):
    rows = []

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
                logger.error("Skipping yes_id=%s because start_reading_order > end_reading_order.", yes_id)
                continue

            rows.append(
                {
                    "yes_id": yes_id,
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "start_reading_order": start_ro,
                    "end_reading_order": end_ro,
                }
            )

    rows.sort(key=lambda x: (x["grouping"], x["patient_id"], x["start_reading_order"], x["end_reading_order"]))
    return rows


def resolve_segment_rows(grouped, indices, grouping, patient_id, start_ro, end_ro):
    key = (grouping, patient_id)
    rows = grouped.get(key)
    idx = indices.get(key)

    if rows is None or idx is None:
        return None

    if start_ro not in idx or end_ro not in idx:
        return None

    s = idx[start_ro]
    e = idx[end_ro]
    if s > e:
        return None

    return rows[s:e + 1]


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


def empty_result(keyword="", matched_row=None, next_row=None, status=""):
    return {
        "matched_keyword": keyword,
        "matched_line_reading_order": "" if matched_row is None else matched_row["reading_order"],
        "matched_line_text": "" if matched_row is None else matched_row["textline"],
        "next_line_reading_order": "" if next_row is None else next_row["reading_order"],
        "next_line_text": "" if next_row is None else next_row["textline"],
        "extracted_date_raw": "",
        "normalized_date_string": "",
        "is_parsable": "0",
        "date_status": status,
    }


def extract_date_for_segment(segment_rows, logger, yes_id, grouping, patient_id, start_ro, end_ro):
    search_rows = segment_rows[:FIRST_N_LINES]

    saw_keyword = False

    for keyword in KEYWORD_PRIORITY:
        keyword_found_this_round = False

        for i, row in enumerate(search_rows):
            if keyword not in row["textline"].lower():
                continue

            keyword_found_this_round = True
            saw_keyword = True

            next_row = search_rows[i + 1] if i + 1 < len(search_rows) else None
            candidate_rows = [row] + ([next_row] if next_row is not None else [])

            first_nonparsable = None

            for candidate_row in candidate_rows:
                raw_candidates = find_date_candidates(candidate_row["textline"])

                for raw_date in raw_candidates:
                    normalized = normalize_ocr_date(raw_date)
                    parsable = is_parsable_normalized_date(normalized)

                    if parsable:
                        return {
                            "matched_keyword": keyword,
                            "matched_line_reading_order": row["reading_order"],
                            "matched_line_text": row["textline"],
                            "next_line_reading_order": "" if next_row is None else next_row["reading_order"],
                            "next_line_text": "" if next_row is None else next_row["textline"],
                            "extracted_date_raw": raw_date,
                            "normalized_date_string": normalized,
                            "is_parsable": "1",
                            "date_status": "found_parsable",
                        }

                    logger.error(
                        "Date candidate not parsable for yes_id=%s %s/%s %s-%s | keyword=%s | raw=%r | normalized=%r",
                        yes_id,
                        grouping,
                        patient_id,
                        start_ro,
                        end_ro,
                        keyword,
                        raw_date,
                        normalized,
                    )

                    if first_nonparsable is None:
                        first_nonparsable = {
                            "matched_keyword": keyword,
                            "matched_line_reading_order": row["reading_order"],
                            "matched_line_text": row["textline"],
                            "next_line_reading_order": "" if next_row is None else next_row["reading_order"],
                            "next_line_text": "" if next_row is None else next_row["textline"],
                            "extracted_date_raw": raw_date,
                            "normalized_date_string": normalized,
                            "is_parsable": "0",
                            "date_status": "found_not_parsable",
                        }

            if first_nonparsable is not None:
                continue

        if keyword_found_this_round:
            continue

    if saw_keyword:
        logger.error(
            "Keyword found but no parsable date found for yes_id=%s %s/%s %s-%s",
            yes_id,
            grouping,
            patient_id,
            start_ro,
            end_ro,
        )
        return empty_result(status="keyword_found_date_not_found")

    logger.error(
        "Date not found for yes_id=%s %s/%s %s-%s",
        yes_id,
        grouping,
        patient_id,
        start_ro,
        end_ro,
    )
    return empty_result(status="no_keyword_found")


def main():
    logger = setup_logger()

    grouped, indices = load_filtered_lines(logger)
    confirmed_yes_rows = load_confirmed_yes_segments(logger)

    output_rows = []
    resolved_count = 0
    unresolved_count = 0

    for seg in confirmed_yes_rows:
        segment_rows = resolve_segment_rows(
            grouped,
            indices,
            seg["grouping"],
            seg["patient_id"],
            seg["start_reading_order"],
            seg["end_reading_order"],
        )

        if segment_rows is None or len(segment_rows) == 0:
            logger.error(
                "Could not resolve segment rows for yes_id=%s %s/%s %s-%s",
                seg["yes_id"],
                seg["grouping"],
                seg["patient_id"],
                seg["start_reading_order"],
                seg["end_reading_order"],
            )
            unresolved_count += 1
            continue

        extracted = extract_date_for_segment(
            segment_rows,
            logger,
            seg["yes_id"],
            seg["grouping"],
            seg["patient_id"],
            seg["start_reading_order"],
            seg["end_reading_order"],
        )

        if extracted["date_status"] == "found_parsable":
            resolved_count += 1
        else:
            unresolved_count += 1

        output_row = {
            "yes_id": seg["yes_id"],
            "grouping": seg["grouping"],
            "patient_id": seg["patient_id"],
            "start_reading_order": seg["start_reading_order"],
            "end_reading_order": seg["end_reading_order"],
            "matched_keyword": clean_csv_text(extracted["matched_keyword"]),
            "matched_line_reading_order": extracted["matched_line_reading_order"],
            "matched_line_text": clean_csv_text(extracted["matched_line_text"]),
            "next_line_reading_order": extracted["next_line_reading_order"],
            "next_line_text": clean_csv_text(extracted["next_line_text"]),
            "extracted_date_raw": clean_csv_text(extracted["extracted_date_raw"]),
            "normalized_date_string": clean_csv_text(extracted["normalized_date_string"]),
            "is_parsable": clean_csv_text(extracted["is_parsable"]),
            "date_status": clean_csv_text(extracted["date_status"]),
        }

        validate_output_row(output_row)
        output_rows.append(output_row)

    for row in output_rows:
        validate_output_row(row)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    logger.info("Finished date extraction debug export.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Total confirmed yes segments processed: %d", len(confirmed_yes_rows))
    logger.info("Parsable dates found: %d", resolved_count)
    logger.info("Unresolved or non-parsable: %d", unresolved_count)


if __name__ == "__main__":
    main()
