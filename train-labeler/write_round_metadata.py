import json
import logging
from datetime import datetime
from pathlib import Path


ROUND_ID = 5
MODEL_IDENTIFIER = "model_round4"
NOTES = ""

LABEL_SOURCE_FILES = [
    "reviewed_segments_round1.csv",
    "reviewed_segments_round2.csv",
    "reviewed_segments_round3.csv",
    "reviewed_segments_round4.csv",
    "reviewed_segments_round5.csv",
]

TRAINING_LABELS_FILE = "training_labels_round5.csv"
TRAINING_LABELS_SPLIT_FILE = "training_labels_round5_split.csv"
CANDIDATE_SEGMENTS_FILE = "candidate_segments_round5.csv"
REVIEWED_SEGMENTS_FILE = "reviewed_segments_round5.csv"
MODEL_OUTPUT_DIR = "model_round5"
METRICS_FILE = "training_metrics_round5.json"

OUTPUT_METADATA_FILE = "round_metadata_round5.json"
LOG_FILE = "write_round_metadata_5.log"


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("write_round_metadata")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


def require_nonempty_string(value: str, field_name: str):
    if value is None or str(value).strip() == "":
        raise ValueError(f"Missing required non-empty value for '{field_name}'.")
    return str(value)


def require_nonempty_list(value, field_name: str):
    if not isinstance(value, list) or len(value) == 0:
        raise ValueError(f"'{field_name}' must be a non-empty list.")
    return value


def validate_existing_path(path_str: str, field_name: str, logger: logging.Logger):
    path = Path(path_str)
    if not path.exists():
        logger.error("Required path for '%s' does not exist: %s", field_name, path.resolve())
        raise FileNotFoundError(f"Required path for '{field_name}' does not exist: {path.resolve()}")
    return path


def main():
    logger = setup_logger()
    logger.info("Starting round metadata write.")

    round_id = ROUND_ID
    model_identifier = require_nonempty_string(MODEL_IDENTIFIER, "MODEL_IDENTIFIER")
    label_source_files = require_nonempty_list(LABEL_SOURCE_FILES, "LABEL_SOURCE_FILES")
    notes = "" if NOTES is None else str(NOTES)

    training_labels_file = require_nonempty_string(TRAINING_LABELS_FILE, "TRAINING_LABELS_FILE")
    training_labels_split_file = require_nonempty_string(
        TRAINING_LABELS_SPLIT_FILE,
        "TRAINING_LABELS_SPLIT_FILE",
    )
    candidate_segments_file = require_nonempty_string(
        CANDIDATE_SEGMENTS_FILE,
        "CANDIDATE_SEGMENTS_FILE",
    )
    reviewed_segments_file = require_nonempty_string(
        REVIEWED_SEGMENTS_FILE,
        "REVIEWED_SEGMENTS_FILE",
    )
    model_output_dir = require_nonempty_string(MODEL_OUTPUT_DIR, "MODEL_OUTPUT_DIR")
    metrics_file = require_nonempty_string(METRICS_FILE, "METRICS_FILE")
    output_metadata_file = require_nonempty_string(
        OUTPUT_METADATA_FILE,
        "OUTPUT_METADATA_FILE",
    )

    validated_label_sources = []
    for label_file in label_source_files:
        require_nonempty_string(label_file, "LABEL_SOURCE_FILES entry")
        validated_label_sources.append(
            str(validate_existing_path(label_file, "LABEL_SOURCE_FILES entry", logger))
        )

    validate_existing_path(training_labels_file, "TRAINING_LABELS_FILE", logger)
    validate_existing_path(training_labels_split_file, "TRAINING_LABELS_SPLIT_FILE", logger)
    validate_existing_path(candidate_segments_file, "CANDIDATE_SEGMENTS_FILE", logger)
    validate_existing_path(reviewed_segments_file, "REVIEWED_SEGMENTS_FILE", logger)
    validate_existing_path(model_output_dir, "MODEL_OUTPUT_DIR", logger)
    validate_existing_path(metrics_file, "METRICS_FILE", logger)

    metadata = {
        "round_id": round_id,
        "model_identifier": model_identifier,
        "label_source_files": label_source_files,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "notes": notes,
        "training_labels_file": training_labels_file,
        "training_labels_split_file": training_labels_split_file,
        "candidate_segments_file": candidate_segments_file,
        "reviewed_segments_file": reviewed_segments_file,
        "model_output_dir": model_output_dir,
        "metrics_file": metrics_file,
    }

    with open(output_metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Round metadata written successfully.")
    logger.info("Round ID: %s", round_id)
    logger.info("Model identifier: %s", model_identifier)
    logger.info("Metadata file: %s", Path(output_metadata_file).resolve())


if __name__ == "__main__":
    main()
