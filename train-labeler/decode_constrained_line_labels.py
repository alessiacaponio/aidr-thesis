import csv
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path


INPUT_CSV = "predicted_line_labels_round6.csv"
OUTPUT_CSV = "decoded_line_labels_round6.csv"
LOG_FILE = "decode_constrained_line_labels_5.log"

PREDICTION_ROUND = 6
EPSILON = 1e-12

LABELS = ["B", "I", "E", "O"]

OUTPUT_COLUMNS = [
    "grouping",
    "patient_id",
    "reading_order",
    "textline",
    "predicted_label",
    "raw_predicted_label",
    "prob_B",
    "prob_I",
    "prob_E",
    "prob_O",
    "max_prob",
    "region_id",
    "prediction_round",
    "decoding_method",
]


START_ALLOWED = {"B", "O"}
END_ALLOWED = {"E", "O"}

ALLOWED_TRANSITIONS = {
    "B": {"I"},
    "I": {"I", "E"},
    "E": {"B", "O"},
    "O": {"B", "O"},
}


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("decode_constrained_line_labels")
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


def parse_required_float(value, field_name: str, row_id: int, logger: logging.Logger):
    if value is None or str(value).strip() == "":
        logger.error("Skipping row %s: missing required field '%s'.", row_id, field_name)
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.error("Skipping row %s: invalid float in field '%s': %r.", row_id, field_name, value)
        return None


def load_prediction_rows(logger: logging.Logger):
    grouped = defaultdict(list)
    total_rows_read = 0
    invalid_rows_skipped = 0

    input_path = Path(INPUT_CSV)
    if not input_path.exists():
        logger.error("Input prediction CSV not found: %s", input_path.resolve())
        raise FileNotFoundError(f"Input prediction CSV not found: {input_path.resolve()}")

    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader, start=2):
            total_rows_read += 1

            grouping = parse_required_nonempty_str(row.get("grouping"), "grouping", row_id, logger)
            patient_id = parse_required_nonempty_str(row.get("patient_id"), "patient_id", row_id, logger)
            reading_order = parse_required_int(row.get("reading_order"), "reading_order", row_id, logger)
            textline = parse_required_nonempty_str(row.get("textline"), "textline", row_id, logger)
            raw_predicted_label = parse_required_nonempty_str(
                row.get("predicted_label"),
                "predicted_label",
                row_id,
                logger,
            )
            region_id = parse_required_int(row.get("region_id"), "region_id", row_id, logger)
            prediction_round = parse_required_int(
                row.get("prediction_round"),
                "prediction_round",
                row_id,
                logger,
            )

            prob_b = parse_required_float(row.get("prob_B"), "prob_B", row_id, logger)
            prob_i = parse_required_float(row.get("prob_I"), "prob_I", row_id, logger)
            prob_e = parse_required_float(row.get("prob_E"), "prob_E", row_id, logger)
            prob_o = parse_required_float(row.get("prob_O"), "prob_O", row_id, logger)
            max_prob = parse_required_float(row.get("max_prob"), "max_prob", row_id, logger)

            if None in (
                grouping,
                patient_id,
                reading_order,
                textline,
                raw_predicted_label,
                region_id,
                prediction_round,
                prob_b,
                prob_i,
                prob_e,
                prob_o,
                max_prob,
            ):
                invalid_rows_skipped += 1
                continue

            if raw_predicted_label not in LABELS:
                logger.error(
                    "Skipping row %s: invalid predicted_label %r.",
                    row_id,
                    raw_predicted_label,
                )
                invalid_rows_skipped += 1
                continue

            probs = {
                "B": max(prob_b, EPSILON),
                "I": max(prob_i, EPSILON),
                "E": max(prob_e, EPSILON),
                "O": max(prob_o, EPSILON),
            }

            key = (grouping, patient_id, region_id)
            grouped[key].append(
                {
                    "grouping": grouping,
                    "patient_id": patient_id,
                    "reading_order": reading_order,
                    "textline": textline,
                    "raw_predicted_label": raw_predicted_label,
                    "region_id": region_id,
                    "prediction_round": prediction_round,
                    "prob_B": prob_b,
                    "prob_I": prob_i,
                    "prob_E": prob_e,
                    "prob_O": prob_o,
                    "max_prob": max_prob,
                    "_probs": probs,
                }
            )

    for key, rows in grouped.items():
        rows.sort(key=lambda r: r["reading_order"])

        seen_orders = set()
        for row in rows:
            ro = row["reading_order"]
            if ro in seen_orders:
                logger.error(
                    "Duplicate reading_order %s found for %s/%s region %s.",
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


def log_prob(p: float) -> float:
    return math.log(max(p, EPSILON))


def viterbi_decode_region(rows):
    n = len(rows)
    if n == 0:
        return []

    dp = []
    backpointer = []

    # t = 0
    first_scores = {}
    first_back = {}
    for label in LABELS:
        if label in START_ALLOWED:
            first_scores[label] = log_prob(rows[0]["_probs"][label])
        else:
            first_scores[label] = float("-inf")
        first_back[label] = None

    dp.append(first_scores)
    backpointer.append(first_back)

    # t > 0
    for t in range(1, n):
        current_scores = {}
        current_back = {}

        for current_label in LABELS:
            best_prev_label = None
            best_score = float("-inf")

            for prev_label in LABELS:
                if current_label not in ALLOWED_TRANSITIONS[prev_label]:
                    continue

                prev_score = dp[t - 1][prev_label]
                if prev_score == float("-inf"):
                    continue

                score = prev_score + log_prob(rows[t]["_probs"][current_label])
                if score > best_score:
                    best_score = score
                    best_prev_label = prev_label

            current_scores[current_label] = best_score
            current_back[current_label] = best_prev_label

        dp.append(current_scores)
        backpointer.append(current_back)

    # choose final label
    best_final_label = None
    best_final_score = float("-inf")
    for label in LABELS:
        if label not in END_ALLOWED:
            continue
        if dp[-1][label] > best_final_score:
            best_final_score = dp[-1][label]
            best_final_label = label

    if best_final_label is None:
        # Fallback should never happen because O is always allowed,
        # but keep a safe fallback.
        return ["O"] * n

    decoded = [None] * n
    decoded[-1] = best_final_label

    for t in range(n - 1, 0, -1):
        decoded[t - 1] = backpointer[t][decoded[t]]

    # extra safety fallback
    decoded = ["O" if label is None else label for label in decoded]
    return decoded


def write_output(decoded_rows):
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(decoded_rows)


def main():
    logger = setup_logger()
    logger.info("Starting constrained decoding of line labels.")

    grouped = load_prediction_rows(logger)

    total_regions = 0
    total_lines = 0
    raw_counts = Counter()
    decoded_counts = Counter()
    changed_count = 0

    decoded_rows = []

    for key in sorted(grouped.keys(), key=lambda x: (x[0], x[1], x[2])):
        rows = grouped[key]
        total_regions += 1
        total_lines += len(rows)

        decoded_labels = viterbi_decode_region(rows)

        for row, decoded_label in zip(rows, decoded_labels):
            raw_counts[row["raw_predicted_label"]] += 1
            decoded_counts[decoded_label] += 1

            if decoded_label != row["raw_predicted_label"]:
                changed_count += 1

            decoded_rows.append(
                {
                    "grouping": row["grouping"],
                    "patient_id": row["patient_id"],
                    "reading_order": row["reading_order"],
                    "textline": row["textline"],
                    "predicted_label": decoded_label,
                    "raw_predicted_label": row["raw_predicted_label"],
                    "prob_B": row["prob_B"],
                    "prob_I": row["prob_I"],
                    "prob_E": row["prob_E"],
                    "prob_O": row["prob_O"],
                    "max_prob": row["max_prob"],
                    "region_id": row["region_id"],
                    "prediction_round": row["prediction_round"],
                    "decoding_method": "viterbi_constrained_bieo",
                }
            )

    decoded_rows.sort(key=lambda r: (r["grouping"], r["patient_id"], r["reading_order"]))
    write_output(decoded_rows)

    logger.info("Finished constrained decoding.")
    logger.info("Output CSV: %s", Path(OUTPUT_CSV).resolve())
    logger.info("Total regions decoded: %d", total_regions)
    logger.info("Total lines decoded: %d", total_lines)
    logger.info("Total labels changed by decoding: %d", changed_count)

    logger.info(
        "Raw predicted counts: B=%d I=%d E=%d O=%d",
        raw_counts["B"], raw_counts["I"], raw_counts["E"], raw_counts["O"]
    )
    logger.info(
        "Decoded predicted counts: B=%d I=%d E=%d O=%d",
        decoded_counts["B"], decoded_counts["I"], decoded_counts["E"], decoded_counts["O"]
    )


if __name__ == "__main__":
    main()
