import re

from bert_score import BERTScorer

from pipeline_config import AIDR_DB
from db_utils import connect_db
from logging_utils import setup_logger

logger = setup_logger("bertscore", "bertscore.log")

GENERATION_TABLE = "epikrise_generations"
EVAL_TABLE = "epikrise_generation_bertscore"

BERTSCORE_MODEL = "NbAiLab/nb-bert-base"
BERTSCORE_NUM_LAYERS = 9
BERTSCORE_BATCH_SIZE = 16

MAX_BERTSCORE_CONTENT_TOKENS = 510
BERTSCORE_TOKENIZER_MAX_LENGTH = 512


def normalize_eval_text(text: str) -> str:
    if text is None:
        return ""

    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def recreate_eval_table(cursor) -> None:
    cursor.execute(f"DROP TABLE IF EXISTS {EVAL_TABLE}")

    cursor.execute(
        f"""
        CREATE TABLE {EVAL_TABLE} (
            patient_id TEXT NOT NULL,
            grouping TEXT NOT NULL,
            dataset_split TEXT NOT NULL,
            epikrise_block_id INTEGER NOT NULL,
            generator_type TEXT NOT NULL,
            model_name TEXT NOT NULL,

            bertscore_model TEXT NOT NULL,
            bertscore_num_layers INTEGER NOT NULL,

            generated_token_count_full INTEGER NOT NULL,
            reference_token_count_full INTEGER NOT NULL,
            generated_token_count_scored INTEGER NOT NULL,
            reference_token_count_scored INTEGER NOT NULL,
            generated_was_truncated INTEGER NOT NULL,
            reference_was_truncated INTEGER NOT NULL,

            bertscore_precision REAL NOT NULL,
            bertscore_recall REAL NOT NULL,
            bertscore_f1 REAL NOT NULL,

            PRIMARY KEY (
                patient_id,
                grouping,
                dataset_split,
                epikrise_block_id,
                generator_type,
                model_name
            )
        )
        """
    )


def fetch_generation_rows(cursor):
    return cursor.execute(
        f"""
        SELECT
            patient_id,
            grouping,
            dataset_split,
            epikrise_block_id,
            generator_type,
            model_name,
            generated_epikrise,
            reference_epikrise
        FROM {GENERATION_TABLE}
        WHERE generated_epikrise IS NOT NULL
          AND reference_epikrise IS NOT NULL
        ORDER BY generator_type, grouping, patient_id, epikrise_block_id
        """
    ).fetchall()


def batched(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def build_bertscorer():
    scorer = BERTScorer(
        model_type=BERTSCORE_MODEL,
        num_layers=BERTSCORE_NUM_LAYERS,
        batch_size=BERTSCORE_BATCH_SIZE,
        lang=None,
        rescale_with_baseline=False,
        use_fast_tokenizer=False,
    )

    scorer._tokenizer.model_max_length = BERTSCORE_TOKENIZER_MAX_LENGTH
    return scorer


def truncate_text_for_bertscore(tokenizer, text: str, max_content_tokens: int):
    full_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
    )
    full_count = len(full_ids)

    if full_count <= max_content_tokens:
        return text, full_count, full_count, 0

    truncated_ids = full_ids[:max_content_tokens]
    truncated_text = tokenizer.decode(
        truncated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    verified_ids = tokenizer.encode(
        truncated_text,
        add_special_tokens=False,
        truncation=False,
    )

    if len(verified_ids) > max_content_tokens:
        verified_ids = verified_ids[:max_content_tokens]
        truncated_text = tokenizer.decode(
            verified_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    return truncated_text, full_count, len(verified_ids), 1


def verify_lengths(tokenizer, texts, label):
    for idx, text in enumerate(texts):
        n_tokens = len(
            tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
            )
        )
        if n_tokens > MAX_BERTSCORE_CONTENT_TOKENS:
            raise ValueError(
                f"{label} item {idx} still exceeds "
                f"{MAX_BERTSCORE_CONTENT_TOKENS} content tokens after truncation: {n_tokens}"
            )

def log_group_averages(cursor) -> None:
    rows = cursor.execute(
        f"""
        SELECT
            generator_type,
            COUNT(*) AS n_rows,

            AVG(bertscore_precision) AS avg_p,
            MIN(bertscore_precision) AS min_p,
            MAX(bertscore_precision) AS max_p,

            AVG(bertscore_recall) AS avg_r,
            MIN(bertscore_recall) AS min_r,
            MAX(bertscore_recall) AS max_r,

            AVG(bertscore_f1) AS avg_f1,
            MIN(bertscore_f1) AS min_f1,
            MAX(bertscore_f1) AS max_f1,

            AVG(generated_was_truncated) AS frac_gen_truncated,
            AVG(reference_was_truncated) AS frac_ref_truncated
        FROM {EVAL_TABLE}
        GROUP BY generator_type
        ORDER BY generator_type
        """
    ).fetchall()

    for (
        generator_type,
        n_rows,
        avg_p,
        min_p,
        max_p,
        avg_r,
        min_r,
        max_r,
        avg_f1,
        min_f1,
        max_f1,
        frac_gen_truncated,
        frac_ref_truncated,
    ) in rows:
        logger.info(
            (
                "BERTScore summary | generator=%s | n=%d | "
                "P(avg/min/max)=%.6f/%.6f/%.6f | "
                "R(avg/min/max)=%.6f/%.6f/%.6f | "
                "F1(avg/min/max)=%.6f/%.6f/%.6f | "
                "gen_truncated_rate=%.4f | ref_truncated_rate=%.4f"
            ),
            generator_type,
            int(n_rows),
            float(avg_p),
            float(min_p),
            float(max_p),
            float(avg_r),
            float(min_r),
            float(max_r),
            float(avg_f1),
            float(min_f1),
            float(max_f1),
            float(frac_gen_truncated),
            float(frac_ref_truncated),
        )

def main():
    logger.info("Starting BERTScore evaluation")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    recreate_eval_table(cursor)
    conn.commit()

    scorer = build_bertscorer()
    scorer_tokenizer = scorer._tokenizer

    rows = fetch_generation_rows(cursor)

    if not rows:
        logger.warning("No generation rows found in %s", GENERATION_TABLE)
        conn.close()
        return

    logger.info("Loaded %d generation rows", len(rows))
    logger.info(
        "Using BERTScore model=%s num_layers=%d tokenizer_max_length=%d content_token_limit=%d",
        BERTSCORE_MODEL,
        BERTSCORE_NUM_LAYERS,
        BERTSCORE_TOKENIZER_MAX_LENGTH,
        MAX_BERTSCORE_CONTENT_TOKENS,
    )

    inserted = 0

    for batch_idx, batch_rows in enumerate(batched(rows, BERTSCORE_BATCH_SIZE), start=1):
        scored_candidates = []
        scored_references = []
        metadata_rows = []

        for row in batch_rows:
            patient_id = row[0]
            grouping = row[1]
            dataset_split = row[2]
            epikrise_block_id = int(row[3])
            generator_type = row[4]
            model_name = row[5]

            generated_text = normalize_eval_text(row[6])
            reference_text = normalize_eval_text(row[7])

            if generated_text == "" or reference_text == "":
                logger.warning(
                    (
                        "Skipping generator=%s patient=%s grouping=%s block=%s "
                        "due to empty generated/reference text."
                    ),
                    generator_type,
                    patient_id,
                    grouping,
                    epikrise_block_id,
                )
                continue

            (
                generated_text_scored,
                generated_full_count,
                generated_scored_count,
                generated_was_truncated,
            ) = truncate_text_for_bertscore(
                scorer_tokenizer,
                generated_text,
                MAX_BERTSCORE_CONTENT_TOKENS,
            )

            (
                reference_text_scored,
                reference_full_count,
                reference_scored_count,
                reference_was_truncated,
            ) = truncate_text_for_bertscore(
                scorer_tokenizer,
                reference_text,
                MAX_BERTSCORE_CONTENT_TOKENS,
            )

            if generated_text_scored.strip() == "" or reference_text_scored.strip() == "":
                logger.warning(
                    (
                        "Skipping generator=%s patient=%s grouping=%s block=%s "
                        "due to empty scored text after normalization/truncation."
                    ),
                    generator_type,
                    patient_id,
                    grouping,
                    epikrise_block_id,
                )
                continue

            scored_candidates.append(generated_text_scored)
            scored_references.append(reference_text_scored)

            metadata_rows.append(
                (
                    patient_id,
                    grouping,
                    dataset_split,
                    epikrise_block_id,
                    generator_type,
                    model_name,
                    generated_full_count,
                    reference_full_count,
                    generated_scored_count,
                    reference_scored_count,
                    generated_was_truncated,
                    reference_was_truncated,
                )
            )

        if not metadata_rows:
            continue

        verify_lengths(scorer_tokenizer, scored_candidates, "candidate")
        verify_lengths(scorer_tokenizer, scored_references, "reference")

        P, R, F1 = scorer.score(scored_candidates, scored_references)

        insert_rows = []
        for meta, p, r, f1 in zip(metadata_rows, P.tolist(), R.tolist(), F1.tolist()):
            insert_rows.append(
                (
                    meta[0],   # patient_id
                    meta[1],   # grouping
                    meta[2],   # dataset_split
                    meta[3],   # epikrise_block_id
                    meta[4],   # generator_type
                    meta[5],   # model_name
                    BERTSCORE_MODEL,
                    BERTSCORE_NUM_LAYERS,
                    meta[6],   # generated_token_count_full
                    meta[7],   # reference_token_count_full
                    meta[8],   # generated_token_count_scored
                    meta[9],   # reference_token_count_scored
                    meta[10],  # generated_was_truncated
                    meta[11],  # reference_was_truncated
                    float(p),
                    float(r),
                    float(f1),
                )
            )

        cursor.executemany(
            f"""
            INSERT INTO {EVAL_TABLE}
            (
                patient_id,
                grouping,
                dataset_split,
                epikrise_block_id,
                generator_type,
                model_name,
                bertscore_model,
                bertscore_num_layers,
                generated_token_count_full,
                reference_token_count_full,
                generated_token_count_scored,
                reference_token_count_scored,
                generated_was_truncated,
                reference_was_truncated,
                bertscore_precision,
                bertscore_recall,
                bertscore_f1
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            insert_rows,
        )
        conn.commit()

        inserted += len(insert_rows)
        logger.info(
            "Processed batch %d | inserted %d rows so far",
            batch_idx,
            inserted,
        )

    log_group_averages(cursor)

    conn.close()
    logger.info("BERTScore evaluation finished | total inserted=%d", inserted)


if __name__ == "__main__":
    main()
