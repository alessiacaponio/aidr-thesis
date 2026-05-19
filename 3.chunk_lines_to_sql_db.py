import csv
import json
from collections import defaultdict
from datetime import datetime

from transformers import AutoTokenizer

from pipeline_config import (
    AIDR_DB,
    MIN_CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    EMBED_MODEL,
    CONF_THRESHOLD,
)

from db_utils import connect_db
from logging_utils import setup_logger
from text_utils import clean_textline

logger = setup_logger("chunk_builder", "chunk_lines_to_sql_db.log")

UNFINISHED_OUTPUT_FILE = "unfinished_high_confidence_lines.csv"


def safe_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def convert_line_date_to_sort(line_date):
    return datetime.strptime(line_date, "%d.%m.%Y").strftime("%Y-%m-%d")


def write_unfinished_high_confidence_lines(cursor):
    rows = cursor.execute(
        """
        SELECT
            grouping,
            patient_id,
            reading_order
        FROM patient_records
        WHERE average_text_conf >= ?
          AND (
              is_epikrise_block IS NULL
              OR line_date IS NULL
          )
        ORDER BY grouping, patient_id, reading_order
        """,
        (CONF_THRESHOLD,),
    ).fetchall()

    if not rows:
        return False

    with open(UNFINISHED_OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["grouping", "patient_id", "reading_order"])
        writer.writerows(rows)

    print(
        f"Found {len(rows)} unfinished high-confidence rows. "
        f"Saved to {UNFINISHED_OUTPUT_FILE}. No chunks were created."
    )

    logger.warning(
        f"Found {len(rows)} unfinished high-confidence rows. "
        f"Saved to {UNFINISHED_OUTPUT_FILE}. Stopping."
    )

    return True


def load_documents(cursor):
    rows = cursor.execute(
        """
        SELECT
            patient_id,
            grouping,
            dataset_split,
            reading_order,
            block_path,
            composed_path,
            textline,
            average_text_conf,
            line_date
        FROM patient_records
        WHERE is_epikrise_block = 0
          AND average_text_conf >= ?
        ORDER BY grouping, patient_id, reading_order
        """,
        (CONF_THRESHOLD,),
    )

    documents = defaultdict(list)

    for (
        patient_id,
        grouping,
        dataset_split,
        reading_order,
        block_path,
        composed_path,
        textline,
        avg_conf,
        line_date,
    ) in rows:

        try:
            line_date_sort = convert_line_date_to_sort(line_date)
        except ValueError:
            raise ValueError(
                f"Invalid line_date '{line_date}' for "
                f"grouping={grouping}, patient_id={patient_id}, "
                f"reading_order={reading_order}. Expected dd.mm.yyyy."
            )

        cleaned = clean_textline(textline)
        key = (patient_id, grouping, dataset_split)

        documents[key].append(
            {
                "reading_order": int(reading_order),
                "block_id": int(block_path),
                "composed_block_id": safe_int(composed_path),
                "text": cleaned,
                "avg_conf": float(avg_conf),
                "line_date_sort": line_date_sort,
            }
        )

    return documents


def tokenize_lines_batch(tokenizer, lines):
    texts = [line["text"] for line in lines]

    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )

    return encoded["input_ids"]


def build_chunks_for_patient(tokenizer, lines):
    lines.sort(key=lambda x: x["reading_order"])

    chunks = []
    chunk_index = 0

    def group_contiguous(items, key_name):
        groups = []
        current = []
        current_key = None

        for item in items:
            item_key = item[key_name]

            if current and item_key != current_key:
                groups.append(current)
                current = []

            current.append(item)
            current_key = item_key

        if current:
            groups.append(current)

        return groups

    def emit_chunk(chunk_lines):
        nonlocal chunk_index

        if not chunk_lines:
            return

        n_tokens = sum(line["_token_count"] for line in chunk_lines)
        chunk_text = "\n".join(line["text"] for line in chunk_lines)
        line_date_sort = chunk_lines[0]["line_date_sort"]

        chunks.append(
            (
                chunk_index,
                chunk_text,
                n_tokens,
                chunk_lines[0]["reading_order"],
                chunk_lines[-1]["reading_order"],
                json.dumps(
                    [line["reading_order"] for line in chunk_lines],
                    ensure_ascii=False,
                ),
                line_date_sort,
            )
        )

        chunk_index += 1

    def split_block_by_lines(block_lines):
        line_chunks = []
        current = []
        current_tokens = 0

        for line in block_lines:
            line_tokens = line["_token_count"]

            if line_tokens > MAX_CHUNK_SIZE:
                if current:
                    line_chunks.append(current)
                    current = []
                    current_tokens = 0

                line_chunks.append([line])
                continue

            if current and current_tokens + line_tokens > MAX_CHUNK_SIZE:
                line_chunks.append(current)
                current = []
                current_tokens = 0

            current.append(line)
            current_tokens += line_tokens

            if current_tokens == MAX_CHUNK_SIZE:
                line_chunks.append(current)
                current = []
                current_tokens = 0

        if current:
            line_chunks.append(current)

        return line_chunks

    def split_composed_by_blocks(composed_lines):
        block_groups = group_contiguous(composed_lines, "block_id")

        subchunks = []
        current = []
        current_tokens = 0

        for block_lines in block_groups:
            block_tokens = sum(line["_token_count"] for line in block_lines)

            if block_tokens > MAX_CHUNK_SIZE:
                if current:
                    subchunks.append(current)
                    current = []
                    current_tokens = 0

                subchunks.extend(split_block_by_lines(block_lines))
                continue

            if current and current_tokens + block_tokens > MAX_CHUNK_SIZE:
                subchunks.append(current)
                current = []
                current_tokens = 0

            current.extend(block_lines)
            current_tokens += block_tokens

            if current_tokens >= MIN_CHUNK_SIZE:
                subchunks.append(current)
                current = []
                current_tokens = 0

        if current:
            subchunks.append(current)

        return subchunks

    date_segments = group_contiguous(lines, "line_date_sort")

    for date_segment in date_segments:
        token_lists = tokenize_lines_batch(tokenizer, date_segment)

        for line, tokens in zip(date_segment, token_lists):
            line["_token_count"] = len(tokens)

        composed_groups = group_contiguous(date_segment, "composed_block_id")

        current_chunk_lines = []
        current_chunk_tokens = 0

        for composed_lines in composed_groups:
            composed_tokens = sum(line["_token_count"] for line in composed_lines)

            if composed_tokens > MAX_CHUNK_SIZE:
                if current_chunk_lines:
                    emit_chunk(current_chunk_lines)
                    current_chunk_lines = []
                    current_chunk_tokens = 0

                for subchunk_lines in split_composed_by_blocks(composed_lines):
                    emit_chunk(subchunk_lines)

                continue

            if (
                current_chunk_lines
                and current_chunk_tokens + composed_tokens > MAX_CHUNK_SIZE
            ):
                emit_chunk(current_chunk_lines)
                current_chunk_lines = []
                current_chunk_tokens = 0

            current_chunk_lines.extend(composed_lines)
            current_chunk_tokens += composed_tokens

            if current_chunk_tokens >= MIN_CHUNK_SIZE:
                emit_chunk(current_chunk_lines)
                current_chunk_lines = []
                current_chunk_tokens = 0

        if current_chunk_lines:
            emit_chunk(current_chunk_lines)

    return chunks


def recreate_document_chunks_table(cursor):
    cursor.execute("DROP TABLE IF EXISTS document_chunks")

    cursor.execute(
        """
        CREATE TABLE document_chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            grouping TEXT NOT NULL,
            dataset_split TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            n_tokens INTEGER NOT NULL,
            global_reading_start INTEGER,
            global_reading_end INTEGER,
            reading_orders_json TEXT,
            line_date_sort TEXT NOT NULL,
            gen_token_count INTEGER
        )
        """
    )


def main():
    logger.info("Starting chunk building")
    logger.info(f"Using confidence threshold: {CONF_THRESHOLD}")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    has_unfinished = write_unfinished_high_confidence_lines(cursor)

    if has_unfinished:
        conn.close()
        logger.info("Chunk building stopped because unfinished rows exist")
        return

    documents = load_documents(cursor)
    logger.info(f"Loaded {len(documents)} patient documents")

    recreate_document_chunks_table(cursor)
    conn.commit()

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)

    total = 0

    for (patient_id, grouping, dataset_split), lines in documents.items():
        chunks = build_chunks_for_patient(tokenizer, lines)

        insert_rows = [
            (
                patient_id,
                grouping,
                dataset_split,
                c[0],
                c[1],
                c[2],
                c[3],
                c[4],
                c[5],
                c[6],
            )
            for c in chunks
        ]

        if insert_rows:
            cursor.executemany(
                """
                INSERT INTO document_chunks (
                    patient_id,
                    grouping,
                    dataset_split,
                    chunk_index,
                    chunk_text,
                    n_tokens,
                    global_reading_start,
                    global_reading_end,
                    reading_orders_json,
                    line_date_sort
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                insert_rows,
            )

        conn.commit()

        logger.info(f"{grouping}/{patient_id} done ({len(chunks)} chunks)")
        total += 1

    conn.close()

    logger.info(f"Processed {total} patients")
    logger.info("Chunk building finished")


if __name__ == "__main__":
    main()
