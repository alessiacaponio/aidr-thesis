import csv
import logging
import math
import string
from collections import Counter, defaultdict
from pathlib import Path


FILTERED_LINES_CSV = "filtered_test_lines.csv"
REVIEWED_SEGMENTS_CSV = "reviewed_segments_round1.csv"
OUTPUT_CSV = "negative_candidate_segments_round1.csv"
LOG_FILE = "sample_negative_candidates_round1.log"

ROUND_ID = 1

MIN_SEGMENT_LINES = 30
MAX_SEGMENT_LINES = 50
PREFERRED_SEGMENT_LINES = 40

MAX_NEGATIVE_CANDIDATES_PER_PATIENT = 4

WINDOW_STRIDE_FOR_REGION_SAMPLING = 20

SOURCE_BOUNDARY_BEFORE = "negative_boundary_before"
SOURCE_BOUNDARY_AFTER = "negative_boundary_after"
SOURCE_HARD = "negative_hard"
SOURCE_EASY = "negative_easy"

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
    logger = logging.getLogger("sample_negative_candidates_round1")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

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
            "Skipping row %s: invalid integer in field '%s': %r.",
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

    path = Path(FILTERED_LINES_CSV)
    if not path.exists():
        logger.error("Filtered lines file not found: %s", path.resolve())
        raise FileNotFoundError(f"Filtered lines file not found: {path.resolve()}")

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
    reviewed_spans = defaultdict(list)
    yes_spans = defaultdict(list)
    max_candidate_id = 0

    total_rows_read = 0
    invalid_rows_skipped = 0

    path = Path(REVIEWED_SEGMENTS_CSV)
    if not path.exists():
        logger.error("Reviewed segments file not found: %s", path.resolve())
        raise FileNotFoundError(f"Reviewed segments file not found: {path.resolve()}")

    with open(REVIEWED_SEGMENTS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_rows_read += 1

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

            max_candidate_id = max(max_candidate_id, candidate_id)

            key = (grouping, patient_id)
            span = {
                "start_reading_order": start_reading_order,
                "end_reading_order": end_reading_order,
                "review_label": review_label,
            }
            reviewed_spans[key].append(span)

            if review_label == "YES":
                yes_spans[key].append(span)

    for key in reviewed_spans:
        reviewed_spans[key].sort(key=lambda s: (s["start_reading_order"], s["end_reading_order"]))
    for key in yes_spans:
        yes_spans[key].sort(key=lambda s: (s["start_reading_order"], s["end_reading_order"]))

    logger.info(
        "Reviewed segments loaded: %d rows read, %d invalid rows skipped, max existing candidate_id=%d.",
        total_rows_read,
        invalid_rows_skipped,
        max_candidate_id,
    )
    return reviewed_spans, yes_spans, max_candidate_id


def reading_order_span_to_indices(rows, index_map, start_order, end_order):
    if start_order not in index_map or end_order not in index_map:
        return None
    start_idx = index_map[start_order]
    end_idx = index_map[end_order]
    if start_idx > end_idx:
        return None
    return start_idx, end_idx


def mark_occupied_from_reviewed(grouped, indices, reviewed_spans, logger: logging.Logger):
    occupied = {}

    for key, rows in grouped.items():
        occupied[key] = [False] * len(rows)

    unresolved_reviewed_spans = 0

    for key, spans in reviewed_spans.items():
        rows = grouped.get(key)
        index_map = indices.get(key)
        if rows is None or index_map is None:
            unresolved_reviewed_spans += 1
            logger.error("Reviewed spans reference missing patient sequence: %s/%s", key[0], key[1])
            continue

        for span in spans:
            resolved = reading_order_span_to_indices(
                rows,
                index_map,
                span["start_reading_order"],
                span["end_reading_order"],
            )
            if resolved is None:
                unresolved_reviewed_spans += 1
                logger.error(
                    "Could not resolve reviewed span for %s/%s (%s-%s).",
                    key[0],
                    key[1],
                    span["start_reading_order"],
                    span["end_reading_order"],
                )
                continue

            start_idx, end_idx = resolved
            for i in range(start_idx, end_idx + 1):
                occupied[key][i] = True

    logger.info("Reviewed occupied masks created. Unresolved reviewed spans: %d", unresolved_reviewed_spans)
    return occupied


def count_free_before(mask, boundary_idx):
    count = 0
    i = boundary_idx - 1
    while i >= 0 and not mask[i]:
        count += 1
        i -= 1
    return count


def count_free_after(mask, boundary_idx):
    count = 0
    i = boundary_idx + 1
    while i < len(mask) and not mask[i]:
        count += 1
        i += 1
    return count


def choose_segment_length(preferred_len, available_len):
    if available_len < MIN_SEGMENT_LINES:
        return None
    return min(max(preferred_len, MIN_SEGMENT_LINES), min(MAX_SEGMENT_LINES, available_len))


def reserve_segment(sampled_mask, start_idx, end_idx):
    for i in range(start_idx, end_idx + 1):
        sampled_mask[i] = True


def overlaps_any(mask_a, start_idx, end_idx):
    return any(mask_a[i] for i in range(start_idx, end_idx + 1))


def line_character_stats(text: str):
    stripped = text.strip()
    total = max(len(stripped), 1)
    letters = sum(ch.isalpha() for ch in stripped)
    digits = sum(ch.isdigit() for ch in stripped)
    punct = sum(ch in string.punctuation for ch in stripped)

    return {
        "length": len(stripped),
        "alpha_ratio": letters / total,
        "digit_ratio": digits / total,
        "punct_ratio": punct / total,
        "short_line": 1 if len(stripped) < 15 else 0,
    }


def score_window(window_rows):
    stats = [line_character_stats(row["textline"]) for row in window_rows]

    avg_len = sum(s["length"] for s in stats) / len(stats)
    avg_alpha = sum(s["alpha_ratio"] for s in stats) / len(stats)
    avg_digit = sum(s["digit_ratio"] for s in stats) / len(stats)
    avg_punct = sum(s["punct_ratio"] for s in stats) / len(stats)
    short_line_ratio = sum(s["short_line"] for s in stats) / len(stats)

    avg_len_norm = min(avg_len / 80.0, 1.0)

    hard_score = (0.45 * avg_alpha) + (0.35 * avg_len_norm) - (0.15 * avg_digit) - (0.05 * avg_punct)
    easy_score = (0.45 * avg_digit) + (0.25 * avg_punct) + (0.30 * short_line_ratio)

    return hard_score, easy_score


def free_regions(mask):
    regions = []
    start = None
    for i, occupied in enumerate(mask):
        if not occupied and start is None:
            start = i
        elif occupied and start is not None:
            regions.append((start, i - 1))
            start = None
    if start is not None:
        regions.append((start, len(mask) - 1))
    return regions


def generate_region_windows(rows, combined_mask):
    windows = []
    for region_start, region_end in free_regions(combined_mask):
        region_len = region_end - region_start + 1
        if region_len < MIN_SEGMENT_LINES:
            continue

        if MIN_SEGMENT_LINES <= region_len <= MAX_SEGMENT_LINES:
            start_idx = region_start
            end_idx = region_end
            hard_score, easy_score = score_window(rows[start_idx : end_idx + 1])
            windows.append((start_idx, end_idx, hard_score, easy_score))
            continue

        preferred_len = PREFERRED_SEGMENT_LINES
        if preferred_len > region_len:
            preferred_len = region_len

        starts = list(range(region_start, region_end - preferred_len + 2, WINDOW_STRIDE_FOR_REGION_SAMPLING))
        last_start = region_end - preferred_len + 1
        if starts and starts[-1] != last_start:
            starts.append(last_start)
        elif not starts:
            starts = [last_start]

        for start_idx in starts:
            end_idx = start_idx + preferred_len - 1
            if end_idx > region_end:
                continue
            hard_score, easy_score = score_window(rows[start_idx : end_idx + 1])
            windows.append((start_idx, end_idx, hard_score, easy_score))

    return windows


def build_candidate_row(rows, start_idx, end_idx, source_label):
    return {
        "grouping": rows[start_idx]["grouping"],
        "patient_id": rows[start_idx]["patient_id"],
        "start_reading_order": rows[start_idx]["reading_order"],
        "end_reading_order": rows[end_idx]["reading_order"],
        "line_count": end_idx - start_idx + 1,
        "source": source_label,
        "_start_idx": start_idx,
        "_end_idx": end_idx,
    }


def sample_boundary_negatives(grouped, indices, yes_spans, reviewed_occupied, logger: logging.Logger):
    sampled = defaultdict(list)
    sampled_masks = {key: [False] * len(rows) for key, rows in grouped.items()}
    source_counter = Counter()

    for key in sorted(yes_spans.keys(), key=lambda x: (x[0], x[1])):
        rows = grouped.get(key)
        index_map = indices.get(key)
        if rows is None or index_map is None:
            continue

        patient_count = 0

        for span in yes_spans[key]:
            if patient_count >= MAX_NEGATIVE_CANDIDATES_PER_PATIENT:
                break

            resolved = reading_order_span_to_indices(
                rows,
                index_map,
                span["start_reading_order"],
                span["end_reading_order"],
            )
            if resolved is None:
                continue

            yes_start_idx, yes_end_idx = resolved
            yes_len = yes_end_idx - yes_start_idx + 1
            preferred_len = min(MAX_SEGMENT_LINES, max(MIN_SEGMENT_LINES, yes_len))

            combined_mask = [
                reviewed_occupied[key][i] or sampled_masks[key][i]
                for i in range(len(rows))
            ]

            # Before
            if patient_count < MAX_NEGATIVE_CANDIDATES_PER_PATIENT:
                available_before = count_free_before(combined_mask, yes_start_idx)
                chosen_len = choose_segment_length(preferred_len, available_before)
                if chosen_len is not None:
                    end_idx = yes_start_idx - 1
                    start_idx = end_idx - chosen_len + 1
                    if not overlaps_any(combined_mask, start_idx, end_idx):
                        sampled[key].append(build_candidate_row(rows, start_idx, end_idx, SOURCE_BOUNDARY_BEFORE))
                        reserve_segment(sampled_masks[key], start_idx, end_idx)
                        source_counter[SOURCE_BOUNDARY_BEFORE] += 1
                        patient_count += 1

            # After
            if patient_count < MAX_NEGATIVE_CANDIDATES_PER_PATIENT:
                combined_mask = [
                    reviewed_occupied[key][i] or sampled_masks[key][i]
                    for i in range(len(rows))
                ]
                available_after = count_free_after(combined_mask, yes_end_idx)
                chosen_len = choose_segment_length(preferred_len, available_after)
                if chosen_len is not None:
                    start_idx = yes_end_idx + 1
                    end_idx = start_idx + chosen_len - 1
                    if not overlaps_any(combined_mask, start_idx, end_idx):
                        sampled[key].append(build_candidate_row(rows, start_idx, end_idx, SOURCE_BOUNDARY_AFTER))
                        reserve_segment(sampled_masks[key], start_idx, end_idx)
                        source_counter[SOURCE_BOUNDARY_AFTER] += 1
                        patient_count += 1

    logger.info(
        "Boundary negatives sampled: before=%d after=%d",
        source_counter[SOURCE_BOUNDARY_BEFORE],
        source_counter[SOURCE_BOUNDARY_AFTER],
    )
    return sampled, sampled_masks, source_counter


def fill_with_region_negatives(grouped, reviewed_occupied, sampled, sampled_masks, logger: logging.Logger):
    source_counter = Counter()

    for key in sorted(grouped.keys(), key=lambda x: (x[0], x[1])):
        rows = grouped[key]
        current_count = len(sampled[key])
        if current_count >= MAX_NEGATIVE_CANDIDATES_PER_PATIENT:
            continue

        combined_mask = [
            reviewed_occupied[key][i] or sampled_masks[key][i]
            for i in range(len(rows))
        ]

        windows = generate_region_windows(rows, combined_mask)
        if not windows:
            continue

        hard_candidates = sorted(
            windows,
            key=lambda x: (-x[2], x[0], x[1]),
        )
        easy_candidates = sorted(
            windows,
            key=lambda x: (-x[3], x[0], x[1]),
        )

        # Fill with hard negatives first
        for start_idx, end_idx, _, _ in hard_candidates:
            if len(sampled[key]) >= MAX_NEGATIVE_CANDIDATES_PER_PATIENT:
                break

            combined_mask = [
                reviewed_occupied[key][i] or sampled_masks[key][i]
                for i in range(len(rows))
            ]
            if overlaps_any(combined_mask, start_idx, end_idx):
                continue

            sampled[key].append(build_candidate_row(rows, start_idx, end_idx, SOURCE_HARD))
            reserve_segment(sampled_masks[key], start_idx, end_idx)
            source_counter[SOURCE_HARD] += 1

        # Then fill remaining slots with easy negatives
        for start_idx, end_idx, _, _ in easy_candidates:
            if len(sampled[key]) >= MAX_NEGATIVE_CANDIDATES_PER_PATIENT:
                break

            combined_mask = [
                reviewed_occupied[key][i] or sampled_masks[key][i]
                for i in range(len(rows))
            ]
            if overlaps_any(combined_mask, start_idx, end_idx):
                continue

            sampled[key].append(build_candidate_row(rows, start_idx, end_idx, SOURCE_EASY))
            reserve_segment(sampled_masks[key], start_idx, end_idx)
            source_counter[SOURCE_EASY] += 1

    logger.info(
        "Region negatives sampled: hard=%d easy=%d",
        source_counter[SOURCE_HARD],
        source_counter[SOURCE_EASY],
    )
    return source_counter


def flatten_sampled(sampled):
    rows = []
    for key in sorted(sampled.keys(), key=lambda x: (x[0], x[1])):
        rows.extend(sampled[key])

    rows.sort(
        key=lambda r: (
            r["grouping"],
            r["patient_id"],
            r["start_reading_order"],
            r["end_reading_order"],
        )
    )
    return rows


def write_output(candidate_rows, starting_candidate_id):
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        candidate_id = starting_candidate_id
        for row in candidate_rows:
            writer.writerow(
                {
                    "candidate_id": candidate_id,
                    "grouping": row["grouping"],
                    "patient_id": row["patient_id"],
                    "start_reading_order": row["start_reading_order"],
                    "end_reading_order": row["end_reading_order"],
                    "line_count": row["line_count"],
                    "source": row["source"],
                    "round_id": ROUND_ID,
                }
            )
            candidate_id += 1


def main():
    logger = setup_logger()
    logger.info("Starting negative candidate sampling for round 1.")

    grouped, indices = load_filtered_lines(logger)
    reviewed_spans, yes_spans, max_existing_candidate_id = load_reviewed_segments(logger)
    reviewed_occupied = mark_occupied_from_reviewed(grouped, indices, reviewed_spans, logger)

    sampled, sampled_masks, boundary_counter = sample_boundary_negatives(
        grouped,
        indices,
        yes_spans,
        reviewed_occupied,
        logger,
    )
    region_counter = fill_with_region_negatives(
        grouped,
        reviewed_occupied,
        sampled,
        sampled_masks,
        logger,
    )

    candidate_rows = flatten_sampled(sampled)
    starting_candidate_id = max_existing_candidate_id + 1
    write_output(candidate_rows, starting_candidate_id)

    total_by_source = Counter(row["source"] for row in candidate_rows)
    patient_counts = {
        key: len(value)
        for key, value in sampled.items()
        if len(value) > 0
    }

    logger.info("Finished negative candidate sampling.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Starting candidate_id for new negatives: %d", starting_candidate_id)
    logger.info("Total new negative candidates sampled: %d", len(candidate_rows))
    logger.info("Patients with at least one sampled negative: %d", len(patient_counts))

    for source_name in sorted(total_by_source.keys()):
        logger.info("Candidates sampled for %s: %d", source_name, total_by_source[source_name])


if __name__ == "__main__":
    main()
