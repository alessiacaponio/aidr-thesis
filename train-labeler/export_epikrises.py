import csv
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path


FILTERED_LINES_CSV = "filtered_test_lines.csv"

REVIEWED_SEGMENT_FILES = [
    "reviewed_segments_round1.csv",
    "reviewed_segments_round2.csv",
    "reviewed_segments_round3.csv",
    "reviewed_segments_round4.csv",
    "reviewed_segments_round5.csv",
    "reviewed_segments_round6.csv",
]

UNCERTAIN_REVIEW_OUTPUT_CSV = "reviewed_uncertain_resolutions.csv"
CONFIRMED_YES_OUTPUT_CSV = "confirmed_yes_segments.csv"
LOG_FILE = "review_uncertain_resolutions.log"

CONTEXT_LINES_BEFORE = 20
CONTEXT_LINES_AFTER = 20

LONG_CANDIDATE_THRESHOLD = 50
LONG_BEGIN_LINES = 15
LONG_MIDDLE_LINES = 20
LONG_END_LINES = 15

UNCERTAIN_OUTPUT_COLUMNS = [
    "uncertain_id",
    "source_review_file",
    "grouping",
    "patient_id",
    "original_start_reading_order",
    "original_end_reading_order",
    "resolution_label",
    "resolved_start_reading_order",
    "resolved_end_reading_order",
    "review_timestamp",
]

YES_OUTPUT_COLUMNS = [
    "yes_id",
    "source",
    "grouping",
    "patient_id",
    "start_reading_order",
    "end_reading_order",
    "review_timestamp",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("review_uncertain_resolutions")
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


def ensure_csv_with_header(path_str, columns):
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        with open(path_str, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()


def load_existing_uncertain_resolutions(logger):
    resolved_ids = set()

    path = Path(UNCERTAIN_REVIEW_OUTPUT_CSV)
    if not path.exists() or path.stat().st_size == 0:
        return resolved_ids

    with open(UNCERTAIN_REVIEW_OUTPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            uncertain_id = parse_required_nonempty_str(row.get("uncertain_id"), "uncertain_id", row_id, logger)
            if uncertain_id is None:
                continue
            resolved_ids.add(uncertain_id)

    return resolved_ids


def load_existing_yes_ids(logger):
    max_yes_id = 0
    existing_yes_keys = set()

    path = Path(CONFIRMED_YES_OUTPUT_CSV)
    if not path.exists() or path.stat().st_size == 0:
        return max_yes_id, existing_yes_keys

    with open(CONFIRMED_YES_OUTPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            yes_id = parse_required_int(row.get("yes_id"), "yes_id", row_id, logger)
            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            start_ro = parse_required_int(row.get("start_reading_order"), "start_reading_order", row_id, logger)
            end_ro = parse_required_int(row.get("end_reading_order"), "end_reading_order", row_id, logger)

            if None in (yes_id, grouping, patient_id, start_ro, end_ro):
                continue

            max_yes_id = max(max_yes_id, yes_id)
            existing_yes_keys.add((grouping, patient_id, start_ro, end_ro))

    return max_yes_id, existing_yes_keys


def load_filtered_lines(logger):
    grouped = defaultdict(list)
    indices = {}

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


def intervals_intersect(a_start, a_end, b_start, b_end):
    return not (a_end < b_start or b_end < a_start)


def subtract_interval(base_start, base_end, cut_start, cut_end):
    if not intervals_intersect(base_start, base_end, cut_start, cut_end):
        return [(base_start, base_end)]

    parts = []
    if cut_start > base_start:
        parts.append((base_start, cut_start - 1))
    if cut_end < base_end:
        parts.append((cut_end + 1, base_end))
    return parts


def load_reviewed_events(logger):
    events_by_patient = defaultdict(list)

    for file_order, reviewed_file in enumerate(REVIEWED_SEGMENT_FILES):
        path = Path(reviewed_file)
        if not path.exists():
            raise FileNotFoundError(f"Reviewed file not found: {path.resolve()}")

        with open(reviewed_file, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_id, row in enumerate(reader, start=2):
                grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
                patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
                start_ro = parse_required_int(row.get("start_reading_order"), "start_reading_order", row_id, logger)
                end_ro = parse_required_int(row.get("end_reading_order"), "end_reading_order", row_id, logger)
                review_label = parse_required_nonempty_str(row.get("review_label"), "review_label", row_id, logger)

                if None in (grouping, patient_id, start_ro, end_ro, review_label):
                    continue

                if review_label not in {"YES", "NO", "UNCERTAIN"}:
                    logger.error("Skipping invalid review_label %r in %s row %s.", review_label, reviewed_file, row_id)
                    continue

                key = (grouping, patient_id)
                uncertain_id = f"{reviewed_file}::{grouping}::{patient_id}::{start_ro}::{end_ro}"

                events_by_patient[key].append(
                    {
                        "file_order": file_order,
                        "row_order": row_id,
                        "source_review_file": reviewed_file,
                        "grouping": grouping,
                        "patient_id": patient_id,
                        "start_reading_order": start_ro,
                        "end_reading_order": end_ro,
                        "review_label": review_label,
                        "uncertain_id": uncertain_id,
                    }
                )

    for key in events_by_patient:
        events_by_patient[key].sort(key=lambda x: (x["file_order"], x["row_order"]))

    return events_by_patient


def build_effective_state(events_by_patient):
    final_yes_by_patient = defaultdict(list)
    effective_no_by_patient = defaultdict(list)
    safe_uncertains = []

    for key, events in events_by_patient.items():
        current_no_parts = []
        current_uncertains = []

        for event in events:
            s = event["start_reading_order"]
            e = event["end_reading_order"]
            label = event["review_label"]

            if label == "YES":
                # YES is permanent. It removes overlap from current NO and UNCERTAIN.
                next_no_parts = []
                for ns, ne in current_no_parts:
                    next_no_parts.extend(subtract_interval(ns, ne, s, e))
                current_no_parts = next_no_parts

                next_uncertains = []
                for u in current_uncertains:
                    if not intervals_intersect(
                        u["start_reading_order"], u["end_reading_order"], s, e
                    ):
                        next_uncertains.append(u)
                current_uncertains = next_uncertains

                final_yes_by_patient[key].append(
                    {
                        "grouping": event["grouping"],
                        "patient_id": event["patient_id"],
                        "start_reading_order": s,
                        "end_reading_order": e,
                        "source_review_file": event["source_review_file"],
                    }
                )

            elif label == "NO":
                # NO only applies where not already covered by permanent YES.
                candidate_parts = [(s, e)]
                for yes_seg in final_yes_by_patient[key]:
                    next_parts = []
                    for ps, pe in candidate_parts:
                        next_parts.extend(
                            subtract_interval(
                                ps, pe,
                                yes_seg["start_reading_order"],
                                yes_seg["end_reading_order"],
                            )
                        )
                    candidate_parts = next_parts

                current_no_parts.extend(candidate_parts)

            elif label == "UNCERTAIN":
                # UNCERTAIN supersedes earlier NO on overlap, but not YES.
                next_no_parts = []
                for ns, ne in current_no_parts:
                    next_no_parts.extend(subtract_interval(ns, ne, s, e))
                current_no_parts = next_no_parts

                intersects_yes = any(
                    intervals_intersect(
                        s, e,
                        yes_seg["start_reading_order"],
                        yes_seg["end_reading_order"],
                    )
                    for yes_seg in final_yes_by_patient[key]
                )

                if not intersects_yes:
                    current_uncertains.append(
                        {
                            "uncertain_id": event["uncertain_id"],
                            "source_review_file": event["source_review_file"],
                            "grouping": event["grouping"],
                            "patient_id": event["patient_id"],
                            "start_reading_order": s,
                            "end_reading_order": e,
                        }
                    )

        effective_no_by_patient[key] = sorted(current_no_parts)
        safe_uncertains.extend(current_uncertains)

    for key in final_yes_by_patient:
        final_yes_by_patient[key].sort(key=lambda x: (x["start_reading_order"], x["end_reading_order"]))

    safe_uncertains.sort(
        key=lambda x: (
            x["grouping"],
            x["patient_id"],
            x["start_reading_order"],
            x["end_reading_order"],
        )
    )

    return final_yes_by_patient, effective_no_by_patient, safe_uncertains


def resolve_span_rows(grouped, indices, grouping, patient_id, start_ro, end_ro):
    key = (grouping, patient_id)
    rows = grouped.get(key)
    idx = indices.get(key)

    if not rows or not idx:
        return None, None, None

    if start_ro not in idx or end_ro not in idx:
        return None, None, None

    s = idx[start_ro]
    e = idx[end_ro]
    if s > e:
        return None, None, None

    return rows, s, e


def print_lines(title, rows):
    print(f"\n{title}\n")
    for row in rows:
        print(f"{row['reading_order']}: {row['textline']}")


def display_uncertain(rows, start_idx, end_idx):
    candidate_rows = rows[start_idx:end_idx + 1]
    pre_context = rows[max(0, start_idx - CONTEXT_LINES_BEFORE):start_idx]
    post_context = rows[end_idx + 1:min(len(rows), end_idx + 1 + CONTEXT_LINES_AFTER)]

    print("\n" + "=" * 100)
    print_lines("[Context BEFORE]", pre_context)

    if len(candidate_rows) <= LONG_CANDIDATE_THRESHOLD:
        print_lines("[UNCERTAIN SEGMENT]", candidate_rows)
    else:
        n = len(candidate_rows)
        begin_rows = candidate_rows[:LONG_BEGIN_LINES]

        middle_start = max(0, (n - LONG_MIDDLE_LINES) // 2)
        middle_end = middle_start + LONG_MIDDLE_LINES
        middle_rows = candidate_rows[middle_start:middle_end]

        end_rows = candidate_rows[-LONG_END_LINES:]

        print_lines("[UNCERTAIN BEGINNING]", begin_rows)
        print_lines("[UNCERTAIN MIDDLE]", middle_rows)
        print_lines("[UNCERTAIN END]", end_rows)

    print_lines("[Context AFTER]", post_context)
    print("=" * 100)


def build_confirmed_boundaries_for_display(final_yes_by_patient, effective_no_by_patient):
    combined = defaultdict(list)

    for key, yeses in final_yes_by_patient.items():
        for seg in yeses:
            combined[key].append(
                {
                    "start_reading_order": seg["start_reading_order"],
                    "end_reading_order": seg["end_reading_order"],
                    "label": "YES",
                }
            )

    for key, no_parts in effective_no_by_patient.items():
        for s, e in no_parts:
            combined[key].append(
                {
                    "start_reading_order": s,
                    "end_reading_order": e,
                    "label": "NO",
                }
            )

    for key in combined:
        combined[key].sort(key=lambda x: (x["start_reading_order"], x["end_reading_order"]))

    return combined


def find_nearest_confirmed_segments(confirmed_segments, start_ro, end_ro):
    before_seg = None
    after_seg = None

    for seg in confirmed_segments:
        if seg["end_reading_order"] < start_ro:
            before_seg = seg
        elif seg["start_reading_order"] > end_ro:
            after_seg = seg
            break

    return before_seg, after_seg


def prompt_resolution():
    while True:
        choice = input("Resolution [y=yes / n=no / q=quit]: ").strip().lower()
        if choice in {"y", "n", "q"}:
            return choice
        print("Invalid input. Please enter y, n, or q.")


def prompt_resolved_bounds(idx_map):
    while True:
        start_text = input("Resolved start line number: ").strip()
        end_text = input("Resolved end line number: ").strip()

        try:
            start_ro = int(start_text)
            end_ro = int(end_text)
        except ValueError:
            print("Start and end must be integers.")
            continue

        if start_ro not in idx_map or end_ro not in idx_map:
            print("Start or end line number not found in filtered lines for this patient.")
            continue

        if idx_map[start_ro] > idx_map[end_ro]:
            print("Start line must come before or equal to end line.")
            continue

        return start_ro, end_ro


def export_effective_yeses(final_yes_by_patient, logger):
    max_yes_id, existing_yes_keys = load_existing_yes_ids(logger)

    all_yes_rows = []
    for key in sorted(final_yes_by_patient.keys(), key=lambda x: (x[0], x[1])):
        for seg in final_yes_by_patient[key]:
            yes_key = (
                seg["grouping"],
                seg["patient_id"],
                seg["start_reading_order"],
                seg["end_reading_order"],
            )
            all_yes_rows.append(
                {
                    "_yes_key": yes_key,
                    "source": "reviewed_yes_existing",
                    "grouping": seg["grouping"],
                    "patient_id": seg["patient_id"],
                    "start_reading_order": seg["start_reading_order"],
                    "end_reading_order": seg["end_reading_order"],
                    "review_timestamp": "",
                }
            )

    all_yes_rows.sort(
        key=lambda x: (
            x["grouping"],
            x["patient_id"],
            x["start_reading_order"],
            x["end_reading_order"],
        )
    )

    rows_to_write = []
    next_yes_id = max_yes_id + 1

    for row in all_yes_rows:
        if row["_yes_key"] in existing_yes_keys:
            continue

        rows_to_write.append(
            {
                "yes_id": next_yes_id,
                "source": row["source"],
                "grouping": row["grouping"],
                "patient_id": row["patient_id"],
                "start_reading_order": row["start_reading_order"],
                "end_reading_order": row["end_reading_order"],
                "review_timestamp": row["review_timestamp"],
            }
        )
        existing_yes_keys.add(row["_yes_key"])
        next_yes_id += 1

    if rows_to_write:
        with open(CONFIRMED_YES_OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=YES_OUTPUT_COLUMNS)
            writer.writerows(rows_to_write)

    return next_yes_id - 1, existing_yes_keys, len(rows_to_write)


def append_new_yes_resolution(
    yes_writer,
    yes_id,
    existing_yes_keys,
    grouping,
    patient_id,
    start_ro,
    end_ro,
    timestamp,
):
    yes_key = (grouping, patient_id, start_ro, end_ro)
    if yes_key in existing_yes_keys:
        return False

    yes_writer.writerow(
        {
            "yes_id": yes_id,
            "source": "reviewed_uncertain_resolved_yes",
            "grouping": grouping,
            "patient_id": patient_id,
            "start_reading_order": start_ro,
            "end_reading_order": end_ro,
            "review_timestamp": timestamp,
        }
    )
    existing_yes_keys.add(yes_key)
    return True


def main():
    logger = setup_logger()
    logger.info("Starting uncertain-resolution review.")

    ensure_csv_with_header(UNCERTAIN_REVIEW_OUTPUT_CSV, UNCERTAIN_OUTPUT_COLUMNS)
    ensure_csv_with_header(CONFIRMED_YES_OUTPUT_CSV, YES_OUTPUT_COLUMNS)

    resolved_ids = load_existing_uncertain_resolutions(logger)
    grouped, indices = load_filtered_lines(logger)
    events_by_patient = load_reviewed_events(logger)
    final_yes_by_patient, effective_no_by_patient, safe_uncertains = build_effective_state(events_by_patient)
    confirmed_boundaries = build_confirmed_boundaries_for_display(final_yes_by_patient, effective_no_by_patient)

    current_yes_id, existing_yes_keys, exported_existing_yes_count = export_effective_yeses(final_yes_by_patient, logger)

    logger.info("Exported %d effective existing YES segments to %s.", exported_existing_yes_count, Path(CONFIRMED_YES_OUTPUT_CSV).resolve())

    skipped_already_done = 0
    skipped_unresolvable = 0
    processed_this_session = 0
    appended_yes_this_session = 0

    with open(UNCERTAIN_REVIEW_OUTPUT_CSV, "a", newline="", encoding="utf-8") as uf, \
            open(CONFIRMED_YES_OUTPUT_CSV, "a", newline="", encoding="utf-8") as yf:

        uncertain_writer = csv.DictWriter(uf, fieldnames=UNCERTAIN_OUTPUT_COLUMNS)
        yes_writer = csv.DictWriter(yf, fieldnames=YES_OUTPUT_COLUMNS)

        total = len(safe_uncertains)

        for i, u in enumerate(safe_uncertains, start=1):
            if u["uncertain_id"] in resolved_ids:
                skipped_already_done += 1
                continue

            rows, start_idx, end_idx = resolve_span_rows(
                grouped,
                indices,
                u["grouping"],
                u["patient_id"],
                u["start_reading_order"],
                u["end_reading_order"],
            )
            if rows is None:
                logger.error("Could not resolve uncertain span: %s", u["uncertain_id"])
                skipped_unresolvable += 1
                continue

            key = (u["grouping"], u["patient_id"])
            before_seg, after_seg = find_nearest_confirmed_segments(
                confirmed_boundaries.get(key, []),
                u["start_reading_order"],
                u["end_reading_order"],
            )

            print(f"\nProgress: {i}/{total}")
            print(f"Uncertain ID: {u['uncertain_id']}")
            print(f"Patient: {u['grouping']}/{u['patient_id']}")
            print(f"Original uncertain span: {u['start_reading_order']} - {u['end_reading_order']}")

            if before_seg is None:
                print("Nearest confirmed segment before: none")
            else:
                print(
                    f"Nearest confirmed segment before: "
                    f"end={before_seg['end_reading_order']} "
                    f"label={before_seg['label']}"
                )

            if after_seg is None:
                print("Nearest confirmed segment after: none")
            else:
                print(
                    f"Nearest confirmed segment after: "
                    f"start={after_seg['start_reading_order']} "
                    f"label={after_seg['label']}"
                )

            display_uncertain(rows, start_idx, end_idx)

            choice = prompt_resolution()
            if choice == "q":
                logger.info("Review stopped by user.")
                break

            timestamp = datetime.now().isoformat(timespec="seconds")

            if choice == "n":
                output_row = {
                    "uncertain_id": u["uncertain_id"],
                    "source_review_file": u["source_review_file"],
                    "grouping": u["grouping"],
                    "patient_id": u["patient_id"],
                    "original_start_reading_order": u["start_reading_order"],
                    "original_end_reading_order": u["end_reading_order"],
                    "resolution_label": "NO",
                    "resolved_start_reading_order": "",
                    "resolved_end_reading_order": "",
                    "review_timestamp": timestamp,
                }
            else:
                idx_map = indices[(u["grouping"], u["patient_id"])]
                resolved_start, resolved_end = prompt_resolved_bounds(idx_map)

                output_row = {
                    "uncertain_id": u["uncertain_id"],
                    "source_review_file": u["source_review_file"],
                    "grouping": u["grouping"],
                    "patient_id": u["patient_id"],
                    "original_start_reading_order": u["start_reading_order"],
                    "original_end_reading_order": u["end_reading_order"],
                    "resolution_label": "YES",
                    "resolved_start_reading_order": resolved_start,
                    "resolved_end_reading_order": resolved_end,
                    "review_timestamp": timestamp,
                }

                current_yes_id += 1
                appended = append_new_yes_resolution(
                    yes_writer,
                    current_yes_id,
                    existing_yes_keys,
                    u["grouping"],
                    u["patient_id"],
                    resolved_start,
                    resolved_end,
                    timestamp,
                )
                if appended:
                    appended_yes_this_session += 1
                    yf.flush()
                else:
                    current_yes_id -= 1

            uncertain_writer.writerow(output_row)
            uf.flush()

            resolved_ids.add(u["uncertain_id"])
            processed_this_session += 1

    logger.info("Finished uncertain-resolution review.")
    logger.info("Uncertain resolution output: %s", Path(UNCERTAIN_REVIEW_OUTPUT_CSV).resolve())
    logger.info("Confirmed YES output: %s", Path(CONFIRMED_YES_OUTPUT_CSV).resolve())
    logger.info("Total safe uncertains available: %d", len(safe_uncertains))
    logger.info("Processed this session: %d", processed_this_session)
    logger.info("Skipped already resolved: %d", skipped_already_done)
    logger.info("Skipped unresolvable: %d", skipped_unresolvable)
    logger.info("Existing YES exported this run: %d", exported_existing_yes_count)
    logger.info("New YES appended from uncertain review: %d", appended_yes_this_session)


if __name__ == "__main__":
    main()
