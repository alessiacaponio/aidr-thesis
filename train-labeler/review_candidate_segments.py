import csv
import logging
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


FILTERED_LINES_CSV = "filtered_test_lines.csv"
CANDIDATE_INPUT_CSV = "candidate_segments_round6.csv"
REVIEW_OUTPUT_CSV = "reviewed_segments_round6.csv"
LOG_FILE = "review_candidate_segments_6.log"

REVIEW_ROUND = 6

CONTEXT_LINES_BEFORE = 10
CONTEXT_LINES_AFTER = 10

LONG_CANDIDATE_THRESHOLD = 40
LONG_BEGIN_LINES = 10
LONG_MIDDLE_LINES = 20
LONG_END_LINES = 10

OUTPUT_COLUMNS = [
    "candidate_id",
    "grouping",
    "patient_id",
    "start_reading_order",
    "end_reading_order",
    "review_label",
    "review_round",
    "review_timestamp",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("review_candidate_segments")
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


def ensure_output_file_exists():
    output_path = Path(REVIEW_OUTPUT_CSV)
    if not output_path.exists() or output_path.stat().st_size == 0:
        with open(REVIEW_OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()


def load_existing_reviews(logger: logging.Logger):
    reviewed_ids = set()
    duplicate_ids = set()
    total_existing_rows = 0

    output_path = Path(REVIEW_OUTPUT_CSV)
    if not output_path.exists() or output_path.stat().st_size == 0:
        return reviewed_ids, duplicate_ids, total_existing_rows

    with open(REVIEW_OUTPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_existing_rows += 1
            candidate_id = parse_required_int(
                row.get("candidate_id"),
                "candidate_id",
                row_id,
                logger,
            )
            if candidate_id is None:
                continue

            if candidate_id in reviewed_ids:
                duplicate_ids.add(candidate_id)
                logger.error(
                    "Duplicate candidate_id found in existing review output: %s",
                    candidate_id,
                )
            reviewed_ids.add(candidate_id)

    return reviewed_ids, duplicate_ids, total_existing_rows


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
                    "Skipping filtered line row %s: textline is missing, empty, or whitespace-only.",
                    row_id,
                )
                invalid_rows_skipped += 1
                continue

            grouped[(grouping, patient_id)].append(
                {
                    "reading_order": reading_order,
                    "textline": str(textline),
                }
            )

    indices = {}
    for key, rows in grouped.items():
        rows.sort(key=lambda r: r["reading_order"])
        idx = {}
        for i, row in enumerate(rows):
            ro = row["reading_order"]
            if ro in idx:
                logger.error(
                    "Duplicate reading_order %s found for filtered lines group %s/%s.",
                    ro,
                    key[0],
                    key[1],
                )
                raise ValueError(
                    f"Duplicate reading_order {ro} found for filtered lines group {key[0]}/{key[1]}"
                )
            idx[ro] = i
        indices[key] = idx

    logger.info("Filtered lines loaded: %d rows read, %d invalid rows skipped.", total_rows_read, invalid_rows_skipped)
    return grouped, indices


def load_candidates(logger: logging.Logger):
    candidates = []
    invalid_rows_skipped = 0

    input_path = Path(CANDIDATE_INPUT_CSV)
    if not input_path.exists():
        logger.error("Candidate input file not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Candidate input file not found: {input_path.resolve()}")

    raw_rows = []
    with open(CANDIDATE_INPUT_CSV, newline="", encoding="utf-8") as f:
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

            if None in (candidate_id, grouping, patient_id, start_reading_order, end_reading_order):
                invalid_rows_skipped += 1
                continue

            raw_rows.append(
                {
                    "candidate_id": candidate_id,
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "start_reading_order": start_reading_order,
                    "end_reading_order": end_reading_order,
                }
            )

    id_counts = Counter(row["candidate_id"] for row in raw_rows)
    duplicate_ids = {candidate_id for candidate_id, count in id_counts.items() if count > 1}

    for duplicate_id in sorted(duplicate_ids):
        logger.error(
            "Duplicate candidate_id found in candidate file: %s. All rows with this candidate_id will be skipped.",
            duplicate_id,
        )

    for row in raw_rows:
        if row["candidate_id"] in duplicate_ids:
            continue
        candidates.append(row)

    logger.info(
        "Candidates loaded: %d valid rows, %d invalid rows skipped, %d duplicate candidate_ids skipped.",
        len(candidates),
        invalid_rows_skipped,
        len(duplicate_ids),
    )
    return candidates


def resolve_candidate_lines(grouped, indices, candidate, logger: logging.Logger):
    key = (candidate["grouping"], candidate["patient_id"])
    rows = grouped.get(key)
    idx = indices.get(key)

    if not rows or not idx:
        logger.error(
            "Candidate %s skipped: patient sequence not found for %s/%s.",
            candidate["candidate_id"],
            candidate["grouping"],
            candidate["patient_id"],
        )
        return None, None, None

    start_order = candidate["start_reading_order"]
    end_order = candidate["end_reading_order"]

    if start_order not in idx or end_order not in idx:
        logger.error(
            "Candidate %s skipped: start or end reading_order not found in filtered lines for %s/%s (start=%s, end=%s).",
            candidate["candidate_id"],
            candidate["grouping"],
            candidate["patient_id"],
            start_order,
            end_order,
        )
        return None, None, None

    start_idx = idx[start_order]
    end_idx = idx[end_order]

    if start_idx > end_idx:
        logger.error(
            "Candidate %s skipped: start_reading_order > end_reading_order after lookup for %s/%s.",
            candidate["candidate_id"],
            candidate["grouping"],
            candidate["patient_id"],
        )
        return None, None, None

    candidate_rows = rows[start_idx : end_idx + 1]
    if not candidate_rows:
        logger.error(
            "Candidate %s skipped: resolved to empty candidate span.",
            candidate["candidate_id"],
        )
        return None, None, None

    return rows, start_idx, end_idx


def print_lines(title: str, rows):
    print(f"\n{title}\n")
    for row in rows:
        print(f"{row['reading_order']}: {row['textline']}")


def display_candidate(rows, start_idx: int, end_idx: int):
    candidate_rows = rows[start_idx : end_idx + 1]
    pre_context = rows[max(0, start_idx - CONTEXT_LINES_BEFORE) : start_idx]
    post_context = rows[end_idx + 1 : min(len(rows), end_idx + 1 + CONTEXT_LINES_AFTER)]

    print("\n" + "=" * 100)

    print_lines("[Context BEFORE]", pre_context)

    if len(candidate_rows) <= LONG_CANDIDATE_THRESHOLD:
        print_lines("[Candidate SEGMENT]", candidate_rows)
    else:
        n = len(candidate_rows)

        begin_rows = candidate_rows[:LONG_BEGIN_LINES]

        middle_start = max(0, (n - LONG_MIDDLE_LINES) // 2)
        middle_end = middle_start + LONG_MIDDLE_LINES
        middle_rows = candidate_rows[middle_start:middle_end]

        end_rows = candidate_rows[-LONG_END_LINES:]

        print_lines("[Candidate BEGINNING]", begin_rows)
        print_lines("[Candidate MIDDLE]", middle_rows)
        print_lines("[Candidate END]", end_rows)

    print_lines("[Context AFTER]", post_context)
    print("=" * 100)


def prompt_review_label():
    prompt = "Review label [y=YES / n=NO / u=UNCERTAIN / q=quit]: "
    while True:
        choice = input(prompt).strip().lower()
        if choice == "y":
            return "YES"
        if choice == "n":
            return "NO"
        if choice == "u":
            return "UNCERTAIN"
        if choice == "q":
            return None
        print("Invalid input. Please enter y, n, u, or q.")


def main():
    logger = setup_logger()
    logger.info("Starting candidate review.")

    ensure_output_file_exists()
    existing_reviewed_ids, existing_output_duplicates, existing_row_count = load_existing_reviews(logger)
    grouped, indices = load_filtered_lines(logger)
    candidates = load_candidates(logger)

    total_candidates = len(candidates)
    newly_reviewed_this_session = 0
    skipped_already_reviewed = 0
    skipped_invalid_or_unresolved = 0

    with open(REVIEW_OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)

        for candidate in candidates:
            candidate_id = candidate["candidate_id"]

            if candidate_id in existing_output_duplicates:
                logger.error(
                    "Candidate %s skipped because duplicate candidate_id already exists in review output.",
                    candidate_id,
                )
                skipped_invalid_or_unresolved += 1
                continue

            if candidate_id in existing_reviewed_ids:
                skipped_already_reviewed += 1
                continue

            rows, start_idx, end_idx = resolve_candidate_lines(grouped, indices, candidate, logger)
            if rows is None:
                skipped_invalid_or_unresolved += 1
                continue

            completed_before_this_candidate = len(existing_reviewed_ids)
            print(
                f"\nProgress: {completed_before_this_candidate}/{total_candidates} completed | "
                f"{total_candidates - completed_before_this_candidate} remaining"
            )
            print(
                f"Candidate ID: {candidate_id} | "
                f"{candidate['grouping']}/{candidate['patient_id']} | "
                f"start={candidate['start_reading_order']} end={candidate['end_reading_order']}"
            )

            display_candidate(rows, start_idx, end_idx)

            review_label = prompt_review_label()
            if review_label is None:
                logger.info("Review stopped by user.")
                break

            output_row = {
                "candidate_id": candidate_id,
                "grouping": candidate["grouping"],
                "patient_id": candidate["patient_id"],
                "start_reading_order": candidate["start_reading_order"],
                "end_reading_order": candidate["end_reading_order"],
                "review_label": review_label,
                "review_round": REVIEW_ROUND,
                "review_timestamp": datetime.now().isoformat(timespec="seconds"),
            }

            writer.writerow(output_row)
            f.flush()

            existing_reviewed_ids.add(candidate_id)
            newly_reviewed_this_session += 1

    total_completed = len(existing_reviewed_ids)
    remaining = max(0, total_candidates - total_completed)

    logger.info("Finished candidate review session.")
    logger.info("Candidate input file: %s", Path(CANDIDATE_INPUT_CSV).resolve())
    logger.info("Review output file: %s", Path(REVIEW_OUTPUT_CSV).resolve())
    logger.info("Total candidates in input: %d", total_candidates)
    logger.info("Existing reviewed rows before session: %d", existing_row_count)
    logger.info("Skipped already reviewed candidates: %d", skipped_already_reviewed)
    logger.info("Newly reviewed this session: %d", newly_reviewed_this_session)
    logger.info("Skipped invalid/unresolved candidates: %d", skipped_invalid_or_unresolved)
    logger.info("Total completed after session: %d", total_completed)
    logger.info("Remaining after session: %d", remaining)


if __name__ == "__main__":
    main()
