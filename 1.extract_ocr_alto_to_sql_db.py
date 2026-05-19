import re
import xml.etree.ElementTree as ET
from pathlib import Path

from pipeline_config import AIDR_DB
from db_utils import connect_db
from logging_utils import setup_logger

logger = setup_logger("extract_ocr", "extract_ocr_alto_to_sql_db.log")

TARGET_GROUPS = {"M_mid", "F_mid", "M_low", "F_low", "M_high", "F_high"}


def get_text_from_textline(textline):
    text, conf = [], 0.0

    for elem in textline:
        if elem.tag.endswith("String"):
            content = elem.attrib.get("CONTENT", "")
            wc = float(elem.attrib.get("WC", "0"))
            text.append(content)
            conf += wc

    if not text:
        return "", 0.0

    return " ".join(text).strip(), conf / len(text)


def extract_numeric_token(raw_id):
    if raw_id is None:
        raise ValueError("Missing ALTO ID")

    token = str(raw_id).split("_")[-1]
    match = re.search(r"(\d+)$", token)

    if not match:
        raise ValueError(f"Could not extract numeric suffix from ALTO ID: {raw_id}")

    return match.group(1)


def flatten_blocks(element, block_path, composed_path):
    flattened = []

    for child in element:
        tag = child.tag.split("}")[-1]

        if tag in ["Layout", "PrintSpace"]:
            flattened.extend(flatten_blocks(child, block_path, composed_path))

        elif tag == "ComposedBlock":
            cb_id = extract_numeric_token(child.attrib.get("ID"))
            flattened.extend(
                flatten_blocks(child, block_path, composed_path + [cb_id])
            )

        elif tag == "TextBlock":
            block_id = extract_numeric_token(child.attrib.get("ID"))
            flattened.extend(
                flatten_blocks(child, block_path + [block_id], composed_path)
            )

        elif tag == "TextLine":
            textline, avg_conf = get_text_from_textline(child)

            if not textline:
                continue

            textline_id = extract_numeric_token(child.attrib.get("ID"))

            flattened.append(
                {
                    "textline": textline,
                    "average_text_conf": round(avg_conf, 2),
                    "textline_id": textline_id,
                    "block_path": block_path.copy(),
                    "composed_path": composed_path.copy(),
                }
            )

    return flattened


def sort_key_for_record(record):
    return (
        tuple(int(x) for x in record["composed_path"]),
        tuple(int(x) for x in record["block_path"]),
        int(record["textline_id"]),
    )


def flatten_alto(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    if root.tag.startswith("{"):
        ns = {"alto": root.tag.split("}")[0].strip("{")}
    else:
        ns = {}

    flattened = []

    for page in root.findall(".//alto:Page", ns):
        flattened.extend(flatten_blocks(page, [], []))

    flattened.sort(key=sort_key_for_record)
    return flattened


def patient_exists(cursor, group, patient):
    cursor.execute(
        """
        SELECT 1
        FROM patient_records
        WHERE grouping = ?
          AND patient_id = ?
        LIMIT 1
        """,
        (group, patient),
    )

    return cursor.fetchone() is not None


def build_rows_for_patient(group, patient, xml_files):
    rows = []
    patient_reading_order = 0

    for xml_file in xml_files:
        records = flatten_alto(xml_file)

        for record in records:
            patient_reading_order += 1

            row = [
                record["textline"],
                record["average_text_conf"],
                record["textline_id"],
                ", ".join(record["block_path"]),
                ", ".join(record["composed_path"]),
                patient_reading_order,
                group,
                patient,
                xml_file.name,
                None,       # is_epikrise_block
                None,       # epikrise_block_id
                None,       # line_date
                "test",     # dataset_split
            ]

            rows.append(row)

    return [tuple(r) for r in rows]


def main():
    logger.info("Starting OCR extraction for selected folders")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patient_records (
            textline TEXT,
            average_text_conf REAL,
            textline_id TEXT,
            block_path TEXT,
            composed_path TEXT,
            reading_order INTEGER,
            grouping TEXT,
            patient_id TEXT,
            source_file TEXT,
            is_epikrise_block INTEGER,
            epikrise_block_id INTEGER,
            line_date TEXT,
            dataset_split TEXT
        )
        """
    )

    conn.commit()

    root_dir = Path.cwd()
    total_inserted = 0
    total_skipped = 0

    for group_name in sorted(TARGET_GROUPS):
        group_dir = root_dir / group_name

        if not group_dir.exists() or not group_dir.is_dir():
            logger.warning(f"Grouping folder not found: {group_name}")
            continue

        for patient_dir in sorted(group_dir.iterdir(), key=lambda p: p.name):
            if not patient_dir.is_dir():
                continue

            if patient_exists(cursor, group_name, patient_dir.name):
                logger.info(
                    f"Skipping existing patient: {group_name}/{patient_dir.name}"
                )
                total_skipped += 1
                continue

            xml_files = sorted(patient_dir.glob("*.xml"), key=lambda p: p.name)

            if not xml_files:
                logger.info(
                    f"No XML files found: {group_name}/{patient_dir.name}"
                )
                continue

            rows = build_rows_for_patient(
                group=group_name,
                patient=patient_dir.name,
                xml_files=xml_files,
            )

            if rows:
                cursor.executemany(
                    """
                    INSERT INTO patient_records (
                        textline,
                        average_text_conf,
                        textline_id,
                        block_path,
                        composed_path,
                        reading_order,
                        grouping,
                        patient_id,
                        source_file,
                        is_epikrise_block,
                        epikrise_block_id,
                        line_date,
                        dataset_split
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

                conn.commit()
                total_inserted += 1

                logger.info(
                    f"Inserted new patient: {group_name}/{patient_dir.name}"
                )

    conn.close()

    logger.info(f"Total new patients inserted: {total_inserted}")
    logger.info(f"Total existing patients skipped: {total_skipped}")
    logger.info("OCR extraction finished")
    print(f"Done. Inserted: {total_inserted}, skipped existing: {total_skipped}")


if __name__ == "__main__":
    main()
