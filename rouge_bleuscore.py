import re

import sacrebleu
from rouge_score import rouge_scorer

from pipeline_config import AIDR_DB
from db_utils import connect_db
from logging_utils import setup_logger

logger = setup_logger("rouge_bleuscore", "rouge_bleuscore.log")

GENERATION_TABLE = "epikrise_generations"
EVAL_TABLE = "epikrise_generation_rouge_bleu"

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]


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

            rouge1_precision REAL NOT NULL,
            rouge1_recall REAL NOT NULL,
            rouge1_f1 REAL NOT NULL,

            rouge2_precision REAL NOT NULL,
            rouge2_recall REAL NOT NULL,
            rouge2_f1 REAL NOT NULL,

            rougeL_precision REAL NOT NULL,
            rougeL_recall REAL NOT NULL,
            rougeL_f1 REAL NOT NULL,

            bleu REAL NOT NULL,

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


def compute_rouge_and_bleu(scorer, generated_text: str, reference_text: str):
    rouge_scores = scorer.score(reference_text, generated_text)

    # sentence_bleu returns a score on the 0-100 scale.
    bleu_score = sacrebleu.sentence_bleu(
        generated_text,
        [reference_text],
        smooth_method="exp",
    ).score

    return {
        "rouge1_precision": float(rouge_scores["rouge1"].precision),
        "rouge1_recall": float(rouge_scores["rouge1"].recall),
        "rouge1_f1": float(rouge_scores["rouge1"].fmeasure),
        "rouge2_precision": float(rouge_scores["rouge2"].precision),
        "rouge2_recall": float(rouge_scores["rouge2"].recall),
        "rouge2_f1": float(rouge_scores["rouge2"].fmeasure),
        "rougeL_precision": float(rouge_scores["rougeL"].precision),
        "rougeL_recall": float(rouge_scores["rougeL"].recall),
        "rougeL_f1": float(rouge_scores["rougeL"].fmeasure),
        "bleu": float(bleu_score),
    }


def log_group_averages(cursor) -> None:
    rows = cursor.execute(
        f"""
        SELECT
            generator_type,
            COUNT(*) AS n_rows,

            AVG(rouge1_f1) AS avg_r1,
            MIN(rouge1_f1) AS min_r1,
            MAX(rouge1_f1) AS max_r1,

            AVG(rouge2_f1) AS avg_r2,
            MIN(rouge2_f1) AS min_r2,
            MAX(rouge2_f1) AS max_r2,

            AVG(rougeL_f1) AS avg_rl,
            MIN(rougeL_f1) AS min_rl,
            MAX(rougeL_f1) AS max_rl,

            AVG(bleu) AS avg_bleu,
            MIN(bleu) AS min_bleu,
            MAX(bleu) AS max_bleu
        FROM {EVAL_TABLE}
        GROUP BY generator_type
        ORDER BY generator_type
        """
    ).fetchall()

    for (
        generator_type,
        n_rows,
        avg_r1,
        min_r1,
        max_r1,
        avg_r2,
        min_r2,
        max_r2,
        avg_rl,
        min_rl,
        max_rl,
        avg_bleu,
        min_bleu,
        max_bleu,
    ) in rows:
        logger.info(
            (
                "ROUGE/BLEU summary | generator=%s | n=%d | "
                "ROUGE-1_F1(avg/min/max)=%.6f/%.6f/%.6f | "
                "ROUGE-2_F1(avg/min/max)=%.6f/%.6f/%.6f | "
                "ROUGE-L_F1(avg/min/max)=%.6f/%.6f/%.6f | "
                "BLEU(avg/min/max)=%.6f/%.6f/%.6f"
            ),
            generator_type,
            int(n_rows),
            float(avg_r1),
            float(min_r1),
            float(max_r1),
            float(avg_r2),
            float(min_r2),
            float(max_r2),
            float(avg_rl),
            float(min_rl),
            float(max_rl),
            float(avg_bleu),
            float(min_bleu),
            float(max_bleu),
        )


def main():
    logger.info("Starting ROUGE/BLEU evaluation")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    recreate_eval_table(cursor)
    conn.commit()

    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=False)

    rows = fetch_generation_rows(cursor)

    if not rows:
        logger.warning("No generation rows found in %s", GENERATION_TABLE)
        conn.close()
        return

    logger.info("Loaded %d generation rows", len(rows))

    insert_rows = []

    for row in rows:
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

        scores = compute_rouge_and_bleu(
            scorer,
            generated_text=generated_text,
            reference_text=reference_text,
        )

        insert_rows.append(
            (
                patient_id,
                grouping,
                dataset_split,
                epikrise_block_id,
                generator_type,
                model_name,
                scores["rouge1_precision"],
                scores["rouge1_recall"],
                scores["rouge1_f1"],
                scores["rouge2_precision"],
                scores["rouge2_recall"],
                scores["rouge2_f1"],
                scores["rougeL_precision"],
                scores["rougeL_recall"],
                scores["rougeL_f1"],
                scores["bleu"],
            )
        )

    if insert_rows:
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
                rouge1_precision,
                rouge1_recall,
                rouge1_f1,
                rouge2_precision,
                rouge2_recall,
                rouge2_f1,
                rougeL_precision,
                rougeL_recall,
                rougeL_f1,
                bleu
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            insert_rows,
        )
        conn.commit()

    logger.info("Inserted %d ROUGE/BLEU rows", len(insert_rows))

    log_group_averages(cursor)

    conn.close()
    logger.info("ROUGE/BLEU evaluation finished")


if __name__ == "__main__":
    main()
