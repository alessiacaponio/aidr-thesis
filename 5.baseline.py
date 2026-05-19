import json
from datetime import datetime

from pipeline_config import (
    AIDR_DB,
    GEN_MODEL,
    MAX_NEW_TOKENS,
    MODEL_MAX_CONTEXT,
    SAFETY_MARGIN,
    TARGET_SPLIT,
    OUTPUT_TABLE,
)

from db_utils import connect_db
from logging_utils import setup_logger
from model_utils import get_gen_tokenizer, generate_text

logger = setup_logger("baseline_generator", "baseline_model.log")


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def convert_line_date_to_sort(line_date):
    return datetime.strptime(line_date, "%d.%m.%Y").strftime("%Y-%m-%d")


def build_prompt(context_text, cutoff_date):
    return f"""Du er en erfaren lege.

Oppgave:
Skriv en presis og klinisk korrekt epikrise på norsk basert kun på dokumentasjonen under.

Instruksjon:
- Bruk kun dokumentasjonen under.
- Dokumentasjonen er filtrert til opplysninger med dato {cutoff_date} eller tidligere.
- Ikke finn på opplysninger som ikke finnes i dokumentasjonen.
- Hvis noe er uklart eller mangler, skriv det nøkternt.
- Skriv som en vanlig norsk epikrise i naturlig klinisk språk.
- Ta med relevante opplysninger om bakgrunn/innleggelsesårsak, sykehusforløp, funn/undersøkelser, behandling, vurdering og plan/oppfølging når dette finnes i dokumentasjonen.
- Ikke bruk faste overskrifter med mindre det fremstår naturlig.

Klinisk dokumentasjon:
{context_text}

Epikrise:
"""


def recreate_output_table(cursor):
    cursor.execute(f"DROP TABLE IF EXISTS {OUTPUT_TABLE}")

    cursor.execute(
        f"""
        CREATE TABLE {OUTPUT_TABLE} (
            patient_id TEXT NOT NULL,
            grouping TEXT NOT NULL,
            dataset_split TEXT NOT NULL,
            epikrise_block_id INTEGER NOT NULL,

            generator_type TEXT NOT NULL,
            model_name TEXT NOT NULL,
            cutoff_date TEXT NOT NULL,

            n_total_used_chunks INTEGER NOT NULL,
            used_chunk_ids_json TEXT NOT NULL,

            prompt_tokens_without_context INTEGER NOT NULL,
            available_context_budget INTEGER NOT NULL,
            used_context_tokens INTEGER NOT NULL,

            generated_epikrise TEXT NOT NULL,
            reference_epikrise TEXT NOT NULL
        )
        """
    )


def fetch_target_blocks(cursor):
    rows = cursor.execute(
        """
        SELECT
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id
        FROM patient_records
        WHERE dataset_split = ?
          AND is_epikrise_block = 1
          AND epikrise_block_id IS NOT NULL
        GROUP BY grouping, patient_id, dataset_split, epikrise_block_id
        ORDER BY grouping, patient_id, epikrise_block_id
        """,
        (TARGET_SPLIT,),
    ).fetchall()

    return rows


def fetch_reference_rows(cursor, grouping, patient_id, dataset_split, epikrise_block_id):
    rows = cursor.execute(
        """
        SELECT
            textline,
            reading_order,
            line_date
        FROM patient_records
        WHERE grouping = ?
          AND patient_id = ?
          AND dataset_split = ?
          AND is_epikrise_block = 1
          AND epikrise_block_id = ?
        ORDER BY reading_order
        """,
        (grouping, patient_id, dataset_split, epikrise_block_id),
    ).fetchall()

    return rows


def validate_and_build_reference(
    reference_rows,
    grouping,
    patient_id,
    dataset_split,
    epikrise_block_id,
):
    if not reference_rows:
        logger.error(
            "Skipping %s/%s split=%s block=%s: no reference rows found.",
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
        )
        return None, None, None

    cutoff_dates = {
        r[2]
        for r in reference_rows
        if r[2] is not None and str(r[2]).strip() != ""
    }

    if not cutoff_dates:
        logger.warning(
            "Skipping %s/%s split=%s block=%s: missing line_date.",
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
        )
        return None, None, None

    if len(cutoff_dates) != 1:
        logger.error(
            "Skipping %s/%s split=%s block=%s: inconsistent line_date values: %s",
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
            sorted(cutoff_dates),
        )
        return None, None, None

    cutoff_date = next(iter(cutoff_dates))

    try:
        cutoff_date_sort = convert_line_date_to_sort(cutoff_date)
    except ValueError:
        logger.error(
            "Skipping %s/%s split=%s block=%s: invalid line_date=%s. Expected dd.mm.yyyy.",
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
            cutoff_date,
        )
        return None, None, None

    reference_text = "\n".join(r[0] for r in reference_rows)

    if reference_text.strip() == "":
        logger.error(
            "Skipping %s/%s split=%s block=%s: reconstructed reference is empty.",
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
        )
        return None, None, None

    return cutoff_date, cutoff_date_sort, reference_text


def fetch_patient_chunks(cursor, grouping, patient_id, dataset_split, cutoff_date_sort):
    rows = cursor.execute(
        """
        SELECT
            chunk_id,
            chunk_index,
            chunk_text,
            gen_token_count,
            line_date_sort,
            global_reading_start
        FROM document_chunks
        WHERE grouping = ?
          AND patient_id = ?
          AND dataset_split = ?
          AND line_date_sort <= ?
        ORDER BY
            line_date_sort DESC,
            global_reading_start ASC
        """,
        (grouping, patient_id, dataset_split, cutoff_date_sort),
    ).fetchall()

    chunks = []

    for r in rows:
        chunks.append(
            {
                "chunk_id": int(r[0]),
                "chunk_index": int(r[1]),
                "chunk_text": r[2],
                "gen_token_count": int(r[3]),
                "line_date_sort": r[4],
                "global_reading_start": int(r[5]),
            }
        )

    return chunks


def pack_context_chunks(chunks, tokenizer, cutoff_date):
    empty_prompt = build_prompt("", cutoff_date)
    prompt_tokens = count_tokens(tokenizer, empty_prompt)

    input_budget = MODEL_MAX_CONTEXT - MAX_NEW_TOKENS - SAFETY_MARGIN
    context_budget = input_budget - prompt_tokens

    if context_budget <= 0:
        raise ValueError(
            f"Non-positive context budget: input_budget={input_budget}, "
            f"prompt_tokens={prompt_tokens}, context_budget={context_budget}"
        )

    used_tokens = 0
    used_chunks = []

    for chunk in chunks:
        token_count = chunk["gen_token_count"]

        if used_tokens + token_count > context_budget:
            break

        used_chunks.append(chunk)
        used_tokens += token_count

    budget = {
        "prompt_tokens_without_context": prompt_tokens,
        "available_context_budget": context_budget,
        "used_context_tokens": used_tokens,
    }

    return used_chunks, budget


def build_context_text(chunks):
    sections = []

    for chunk in chunks:
        sections.append(
            "\n".join(
                [
                    f"[Chunk {chunk['chunk_id']}]",
                    f"[Dato {chunk['line_date_sort']}]",
                    chunk["chunk_text"],
                ]
            )
        )

    return "\n\n".join(sections)


def main():
    logger.info("Starting baseline generation")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    recreate_output_table(cursor)
    conn.commit()

    tokenizer = get_gen_tokenizer()

    targets = fetch_target_blocks(cursor)
    logger.info("Found %d target epikrise blocks", len(targets))

    total_generated = 0
    total_skipped = 0

    for i, row in enumerate(targets, start=1):
        grouping, patient_id, dataset_split, epikrise_block_id = row

        logger.info(
            "[%d/%d] Processing grouping=%s patient=%s split=%s block=%s",
            i,
            len(targets),
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
        )

        reference_rows = fetch_reference_rows(
            cursor,
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
        )

        cutoff_date, cutoff_date_sort, reference_epikrise = validate_and_build_reference(
            reference_rows,
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
        )

        if cutoff_date is None or cutoff_date_sort is None or reference_epikrise is None:
            total_skipped += 1
            continue

        patient_chunks = fetch_patient_chunks(
            cursor,
            grouping,
            patient_id,
            dataset_split,
            cutoff_date_sort,
        )

        if not patient_chunks:
            logger.error(
                "Skipping %s/%s split=%s block=%s: no patient chunks found.",
                grouping,
                patient_id,
                dataset_split,
                epikrise_block_id,
            )
            total_skipped += 1
            continue

        used_chunks, budget = pack_context_chunks(
            patient_chunks,
            tokenizer,
            cutoff_date,
        )

        if not used_chunks:
            logger.error(
                "Skipping %s/%s split=%s block=%s: no usable chunks fit in context budget.",
                grouping,
                patient_id,
                dataset_split,
                epikrise_block_id,
            )
            total_skipped += 1
            continue

        context_text = build_context_text(used_chunks)
        prompt = build_prompt(context_text, cutoff_date)

        generated_epikrise = generate_text(
            prompt,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        cursor.execute(
            f"""
            INSERT INTO {OUTPUT_TABLE}
            (
                patient_id,
                grouping,
                dataset_split,
                epikrise_block_id,
                generator_type,
                model_name,
                cutoff_date,
                n_total_used_chunks,
                used_chunk_ids_json,
                prompt_tokens_without_context,
                available_context_budget,
                used_context_tokens,
                generated_epikrise,
                reference_epikrise
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                grouping,
                dataset_split,
                int(epikrise_block_id),
                "baseline",
                GEN_MODEL,
                cutoff_date,
                len(used_chunks),
                json.dumps(
                    [c["chunk_id"] for c in used_chunks],
                    ensure_ascii=False,
                ),
                budget["prompt_tokens_without_context"],
                budget["available_context_budget"],
                budget["used_context_tokens"],
                generated_epikrise,
                reference_epikrise,
            ),
        )

        conn.commit()
        total_generated += 1

    conn.close()

    logger.info("Baseline generation finished")
    logger.info("Total generated: %d", total_generated)
    logger.info("Total skipped: %d", total_skipped)


if __name__ == "__main__":
    main()
