import json
from datetime import datetime

import numpy as np

from pipeline_config import (
    AIDR_DB,
    GEN_MODEL,
    EMBEDDINGS_FILE,
    CHUNK_IDS_FILE,
    GENERIC_RETRIEVAL_QUERY,
    MAX_NEW_TOKENS,
    MODEL_MAX_CONTEXT,
    SAFETY_MARGIN,
    MAX_RAG_RETRIEVED_CHUNKS,
    TARGET_SPLIT,
    OUTPUT_TABLE,
)

from db_utils import connect_db
from logging_utils import setup_logger
from model_utils import (
    get_gen_tokenizer,
    embed_query,
    generate_text,
)

logger = setup_logger("rag", "rag_model.log")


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


def rank_chunks_for_rag(patient_chunks, embedding_matrix, row_lookup, query_embedding):
    subset_rows = []
    subset_chunks = []

    for chunk in patient_chunks:
        row_idx = row_lookup.get(chunk["chunk_id"])

        if row_idx is None:
            continue

        subset_rows.append(row_idx)
        subset_chunks.append(chunk)

    if not subset_rows:
        return []

    candidate_embeddings = embedding_matrix[subset_rows]
    scores = np.dot(candidate_embeddings, query_embedding)

    ranked = []

    for chunk, score in zip(subset_chunks, scores):
        enriched = dict(chunk)
        enriched["retrieval_score"] = float(score)
        ranked.append(enriched)

    ranked.sort(
        key=lambda x: (
            -x["retrieval_score"],
            x["line_date_sort"],
            x["global_reading_start"],
        )
    )

    return ranked


def pack_context_chunks(ranked_chunks, tokenizer, cutoff_date):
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
    packed = []

    for chunk in ranked_chunks:
        token_count = chunk["gen_token_count"]

        if used_tokens + token_count > context_budget:
            continue

        packed.append(chunk)
        used_tokens += token_count

        if len(packed) >= MAX_RAG_RETRIEVED_CHUNKS:
            break

    packed.sort(
        key=lambda x: (
            x["line_date_sort"],
            x["global_reading_start"],
        ),
        reverse=False,
    )

    packed.sort(
        key=lambda x: (
            x["line_date_sort"],
        ),
        reverse=True,
    )

    budget = {
        "prompt_tokens_without_context": prompt_tokens,
        "available_context_budget": context_budget,
        "used_context_tokens": used_tokens,
    }

    return packed, budget


def build_context_text(chunks):
    sections = []

    for i, chunk in enumerate(chunks, start=1):
        sections.append(
            "\n".join(
                [
                    (
                        f"[Hentet kontekst {i} | "
                        f"chunk_id {chunk['chunk_id']} | "
                        f"dato {chunk['line_date_sort']} | "
                        f"score {chunk['retrieval_score']:.6f}]"
                    ),
                    chunk["chunk_text"],
                ]
            )
        )

    return "\n\n".join(sections)


def log_retrieved_chunks(grouping, patient_id, dataset_split, epikrise_block_id, chunks):
    if not chunks:
        logger.info(
            "No retrieved chunks to log for %s/%s split=%s block=%s",
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
        )
        return

    logger.info(
        "Retrieved %d chunks for %s/%s split=%s block=%s",
        len(chunks),
        grouping,
        patient_id,
        dataset_split,
        epikrise_block_id,
    )

    for rank, chunk in enumerate(chunks, start=1):
        logger.info(
            "Retrieved rank=%d chunk_id=%s chunk_index=%s score=%.6f tokens=%s date=%s reading_start=%s",
            rank,
            chunk["chunk_id"],
            chunk["chunk_index"],
            chunk["retrieval_score"],
            chunk["gen_token_count"],
            chunk["line_date_sort"],
            chunk["global_reading_start"],
        )


def main():
    logger.info("Starting RAG generation")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    tokenizer = get_gen_tokenizer()

    embedding_matrix = np.load(EMBEDDINGS_FILE)

    with open(CHUNK_IDS_FILE, "r", encoding="utf-8") as f:
        chunk_ids = json.load(f)

    row_lookup = {int(cid): i for i, cid in enumerate(chunk_ids)}

    query_embedding = embed_query(GENERIC_RETRIEVAL_QUERY)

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
                "Skipping %s/%s split=%s block=%s: no eligible patient chunks found.",
                grouping,
                patient_id,
                dataset_split,
                epikrise_block_id,
            )
            total_skipped += 1
            continue

        ranked_patient_chunks = rank_chunks_for_rag(
            patient_chunks,
            embedding_matrix,
            row_lookup,
            query_embedding,
        )

        if not ranked_patient_chunks:
            logger.error(
                "Skipping %s/%s split=%s block=%s: no rankable patient chunks found.",
                grouping,
                patient_id,
                dataset_split,
                epikrise_block_id,
            )
            total_skipped += 1
            continue

        used_chunks, budget = pack_context_chunks(
            ranked_patient_chunks,
            tokenizer,
            cutoff_date,
        )

        if not used_chunks:
            logger.error(
                "Skipping %s/%s split=%s block=%s: no usable ranked chunks fit in context budget.",
                grouping,
                patient_id,
                dataset_split,
                epikrise_block_id,
            )
            total_skipped += 1
            continue

        log_retrieved_chunks(
            grouping,
            patient_id,
            dataset_split,
            epikrise_block_id,
            used_chunks,
        )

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
                "rag",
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

    logger.info("RAG generation finished")
    logger.info("Total generated: %d", total_generated)
    logger.info("Total skipped: %d", total_skipped)


if __name__ == "__main__":
    main()
