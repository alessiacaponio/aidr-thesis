from datetime import datetime

from pipeline_config import AIDR_DB
from db_utils import connect_db
from logging_utils import setup_logger

logger = setup_logger(
    "manual_label_sections",
    "manual_label_sections.log",
)

INVALID_DATE = "99.99.9999"


def validate_required_columns(cursor):
    cursor.execute("PRAGMA table_info(patient_records)")
    columns = {row[1] for row in cursor.fetchall()}

    required_columns = {
        "grouping",
        "patient_id",
        "reading_order",
        "is_epikrise_block",
        "epikrise_block_id",
        "line_date",
    }

    missing = required_columns - columns
    if missing:
        raise RuntimeError(
            f"Missing required columns in patient_records: {sorted(missing)}"
        )


def is_valid_date(value):
    try:
        datetime.strptime(value, "%d.%m.%Y")
        return True
    except ValueError:
        return False


def section_label(value):
    if value == 1:
        return "yes"
    if value == 0:
        return "no"
    if value == 2:
        return "invalid"
    return "unknown"


def get_next_unfinished_row(cursor):
    cursor.execute(
        """
        SELECT grouping, patient_id, reading_order
        FROM patient_records
        WHERE is_epikrise_block IS NULL
           OR line_date IS NULL
        ORDER BY grouping, patient_id, reading_order
        LIMIT 1
        """
    )
    return cursor.fetchone()


def get_patient_max_reading_order(cursor, grouping, patient_id):
    cursor.execute(
        """
        SELECT MAX(reading_order)
        FROM patient_records
        WHERE grouping = ?
          AND patient_id = ?
        """,
        (grouping, patient_id),
    )
    return cursor.fetchone()[0]


def get_next_completed_after_start(cursor, grouping, patient_id, start_order):
    cursor.execute(
        """
        SELECT MIN(reading_order)
        FROM patient_records
        WHERE grouping = ?
          AND patient_id = ?
          AND reading_order >= ?
          AND is_epikrise_block IS NOT NULL
          AND line_date IS NOT NULL
        """,
        (grouping, patient_id, start_order),
    )
    return cursor.fetchone()[0]


def get_next_epikrise_block_id(cursor, grouping, patient_id):
    cursor.execute(
        """
        SELECT COALESCE(MAX(epikrise_block_id), 0) + 1
        FROM patient_records
        WHERE grouping = ?
          AND patient_id = ?
          AND is_epikrise_block = 1
        """,
        (grouping, patient_id),
    )
    return cursor.fetchone()[0]


def get_previous_epikrise(cursor, grouping, patient_id, start_order):
    cursor.execute(
        """
        SELECT epikrise_block_id, line_date
        FROM patient_records
        WHERE grouping = ?
          AND patient_id = ?
          AND reading_order < ?
          AND is_epikrise_block = 1
          AND epikrise_block_id IS NOT NULL
          AND line_date IS NOT NULL
        ORDER BY reading_order DESC
        LIMIT 1
        """,
        (grouping, patient_id, start_order),
    )
    return cursor.fetchone()


def get_last_completed_section(cursor, grouping, patient_id, start_order):
    cursor.execute(
        """
        SELECT
            reading_order,
            is_epikrise_block,
            epikrise_block_id,
            line_date
        FROM patient_records
        WHERE grouping = ?
          AND patient_id = ?
          AND reading_order < ?
          AND is_epikrise_block IS NOT NULL
          AND line_date IS NOT NULL
        ORDER BY reading_order DESC
        """,
        (grouping, patient_id, start_order),
    )

    rows = cursor.fetchall()
    if not rows:
        return None

    last_order, last_flag, last_block_id, last_date = rows[0]

    section_start = last_order
    section_end = last_order
    expected_order = last_order

    for reading_order, flag, block_id, line_date in rows:
        same_section = (
            flag == last_flag
            and block_id == last_block_id
            and line_date == last_date
            and reading_order == expected_order
        )

        if not same_section:
            break

        section_start = reading_order
        expected_order -= 1

    return {
        "start": section_start,
        "end": section_end,
        "is_epikrise_block": last_flag,
        "epikrise_block_id": last_block_id,
        "line_date": last_date,
    }


def print_last_completed_section(section):
    if section is None:
        print("Last completed section: none")
        return

    print("Last completed section:")
    print(f"  start reading_order: {section['start']}")
    print(f"  end reading_order:   {section['end']}")
    print(f"  epikrise:            {section_label(section['is_epikrise_block'])}")
    print(f"  epikrise_block_id:   {section['epikrise_block_id']}")
    print(f"  line_date:           {section['line_date']}")


def ask_end_order(start_order, max_allowed_order):
    while True:
        value = input(
            f"End reading_order [{start_order}-{max_allowed_order}] or q: "
        ).strip()

        if value.lower() == "q":
            return None

        if not value.isdigit():
            print("Enter a number or q.")
            continue

        end_order = int(value)

        if end_order < start_order:
            print("End reading_order cannot be before start reading_order.")
            continue

        if end_order > max_allowed_order:
            print(f"End reading_order cannot be greater than {max_allowed_order}.")
            continue

        return end_order


def ask_section_type():
    while True:
        value = input("Epikrise? yes/no/invalid or q: ").strip().lower()

        if value == "q":
            return None

        if value in {"yes", "y"}:
            return "yes"

        if value in {"no", "n"}:
            return "no"

        if value in {"invalid", "i"}:
            return "invalid"

        print("Enter yes, no, invalid, or q.")


def ask_yes_no(prompt):
    while True:
        value = input(prompt).strip().lower()

        if value == "q":
            return None

        if value in {"yes", "y"}:
            return True

        if value in {"no", "n"}:
            return False

        print("Enter yes, no, or q.")


def ask_line_date():
    while True:
        value = input("line_date dd.mm.yyyy or q: ").strip()

        if value.lower() == "q":
            return None

        if not is_valid_date(value):
            print("Invalid date. Use dd.mm.yyyy, for example 02.12.2001.")
            continue

        return value


def update_section(
    cursor,
    grouping,
    patient_id,
    start_order,
    end_order,
    is_epikrise_block,
    epikrise_block_id,
    line_date,
):
    cursor.execute(
        """
        UPDATE patient_records
        SET
            is_epikrise_block = ?,
            epikrise_block_id = ?,
            line_date = ?
        WHERE grouping = ?
          AND patient_id = ?
          AND reading_order BETWEEN ? AND ?
        """,
        (
            is_epikrise_block,
            epikrise_block_id,
            line_date,
            grouping,
            patient_id,
            start_order,
            end_order,
        ),
    )


def main():
    logger.info("Starting manual section labeling")

    conn = connect_db(AIDR_DB)
    cursor = conn.cursor()

    validate_required_columns(cursor)

    while True:
        next_row = get_next_unfinished_row(cursor)

        if next_row is None:
            print("All rows have been labeled. Finished.")
            logger.info("All rows have been labeled")
            break

        grouping, patient_id, start_order = next_row

        patient_max_order = get_patient_max_reading_order(
            cursor,
            grouping,
            patient_id,
        )

        next_completed = get_next_completed_after_start(
            cursor,
            grouping,
            patient_id,
            start_order,
        )

        if next_completed is None:
            max_allowed_order = patient_max_order
        else:
            max_allowed_order = next_completed - 1

        print()
        print(f"Patient: grouping={grouping}, patient_id={patient_id}")
        print(f"Start reading_order: {start_order}")

        last_section = get_last_completed_section(
            cursor,
            grouping,
            patient_id,
            start_order,
        )
        print_last_completed_section(last_section)

        end_order = ask_end_order(start_order, max_allowed_order)
        if end_order is None:
            print("Stopped. You can continue later.")
            logger.info("User quit during end_order input")
            break

        section_type = ask_section_type()
        if section_type is None:
            print("Stopped. You can continue later.")
            logger.info("User quit during section_type input")
            break

        if section_type == "yes":
            previous_epikrise = get_previous_epikrise(
                cursor,
                grouping,
                patient_id,
                start_order,
            )

            if previous_epikrise is not None:
                previous_block_id, previous_date = previous_epikrise

                print(
                    f"Previous epikrise: "
                    f"block_id={previous_block_id}, "
                    f"line_date={previous_date}"
                )

                use_previous = ask_yes_no(
                    "Is this part of the previous epikrise? yes/no or q: "
                )

                if use_previous is None:
                    print("Stopped. You can continue later.")
                    logger.info("User quit during previous epikrise input")
                    break

                if use_previous:
                    is_epikrise_block = 1
                    epikrise_block_id = previous_block_id
                    line_date = previous_date
                else:
                    is_epikrise_block = 1
                    epikrise_block_id = get_next_epikrise_block_id(
                        cursor,
                        grouping,
                        patient_id,
                    )
                    line_date = ask_line_date()

                    if line_date is None:
                        print("Stopped. You can continue later.")
                        logger.info("User quit during line_date input")
                        break

            else:
                is_epikrise_block = 1
                epikrise_block_id = get_next_epikrise_block_id(
                    cursor,
                    grouping,
                    patient_id,
                )
                line_date = ask_line_date()

                if line_date is None:
                    print("Stopped. You can continue later.")
                    logger.info("User quit during line_date input")
                    break

        elif section_type == "no":
            is_epikrise_block = 0
            epikrise_block_id = None
            line_date = ask_line_date()

            if line_date is None:
                print("Stopped. You can continue later.")
                logger.info("User quit during line_date input")
                break

        elif section_type == "invalid":
            is_epikrise_block = 2
            epikrise_block_id = None
            line_date = INVALID_DATE

        else:
            raise ValueError(f"Unknown section_type: {section_type}")

        update_section(
            cursor=cursor,
            grouping=grouping,
            patient_id=patient_id,
            start_order=start_order,
            end_order=end_order,
            is_epikrise_block=is_epikrise_block,
            epikrise_block_id=epikrise_block_id,
            line_date=line_date,
        )

        conn.commit()

        logger.info(
            f"Labeled grouping={grouping} patient_id={patient_id} "
            f"start={start_order} end={end_order} "
            f"is_epikrise_block={is_epikrise_block} "
            f"epikrise_block_id={epikrise_block_id} "
            f"line_date={line_date}"
        )

        print("Saved.")

    conn.close()
    logger.info("Manual section labeling finished")


if __name__ == "__main__":
    main()
