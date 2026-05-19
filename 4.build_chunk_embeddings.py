import json
import numpy as np

from pipeline_config import (
    AIDR_DB,
    EMBEDDINGS_FILE,
    CHUNK_IDS_FILE,
)

from model_utils import (
    embed_texts,
    get_gen_tokenizer,
)

from db_utils import connect_db
from logging_utils import setup_logger

logger = setup_logger(
    "chunk_embeddings",
    "build_chunk_embeddings.log",
)

BATCH_SIZE = 256


def main():
    logger.info("Starting chunk embedding build")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    rows = cursor.execute(
        """
        SELECT chunk_id, chunk_text
        FROM document_chunks
        ORDER BY chunk_id
        """
    ).fetchall()

    chunk_ids = [int(r[0]) for r in rows]
    texts = [r[1] for r in rows]

    logger.info(f"Loaded {len(texts)} chunks")

    embedding_batches = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i + BATCH_SIZE]

        batch_embeddings = embed_texts(batch_texts)
        embedding_batches.append(batch_embeddings)

        if i % (BATCH_SIZE * 10) == 0:
            logger.info(f"Embedded {i}/{len(texts)}")

    embeddings = np.vstack(embedding_batches)

    np.save(EMBEDDINGS_FILE, embeddings)

    with open(CHUNK_IDS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunk_ids, f)

    logger.info("Embeddings saved")

    tokenizer = get_gen_tokenizer()

    token_counts = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i + BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )

        token_counts.extend(len(ids) for ids in encoded["input_ids"])

    update_rows = list(zip(token_counts, chunk_ids))

    cursor.executemany(
        """
        UPDATE document_chunks
        SET gen_token_count = ?
        WHERE chunk_id = ?
        """,
        update_rows,
    )

    conn.commit()
    conn.close()

    logger.info("Token counts stored")
    logger.info("Chunk embedding build finished")


if __name__ == "__main__":
    main()
