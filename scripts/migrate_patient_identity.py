
import argparse
import sys

from sqlalchemy import text

from app.database.connection import engine


# -------------------------------------------------
# Expected production database configuration
# -------------------------------------------------

EXPECTED_HOST = (
    "ep-weathered-morning-bii88slm-pooler."
    "c-5.ap-southeast-1.aws.neon.tech"
)

EXPECTED_DATABASE = "neondb"

EXPECTED_PATIENTS = 20
EXPECTED_APPOINTMENTS = 29
EXPECTED_KNOWLEDGE_CHUNKS = 8

CONFIRMATION = "MIGRATE-PRODUCTION"


def verify_database(connection):
    """Verify that the migration targets the intended database."""

    result = connection.execute(
        text("""
            SELECT
                current_database() AS database_name,
                inet_server_addr() AS server_address
        """)
    ).mappings().one()

    url = engine.url

    if url.host != EXPECTED_HOST:
        raise RuntimeError(
            f"Unexpected database host: {url.host}"
        )

    if result["database_name"] != EXPECTED_DATABASE:
        raise RuntimeError(
            f"Unexpected database: {result['database_name']}"
        )

    print("Database host:", url.host)
    print("Database name:", result["database_name"])
    print("Database target verified.")


def get_record_counts(connection):
    """Return current operational and knowledge-base counts."""

    return connection.execute(
        text("""
            SELECT
                (SELECT COUNT(*) FROM public.patients)
                    AS patients,
                (SELECT COUNT(*) FROM public.appointments)
                    AS appointments,
                (SELECT COUNT(*) FROM public.knowledge_chunks)
                    AS knowledge_chunks
        """)
    ).mappings().one()


def verify_initial_schema(connection):
    """Ensure migration has not already been applied."""

    columns = connection.execute(
        text("""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'patients'
        """)
    ).scalars().all()

    if "normalized_name" in columns:
        raise RuntimeError(
            "normalized_name already exists. "
            "Migration will not run twice."
        )

    constraint_exists = connection.execute(
        text("""
            SELECT EXISTS (
                SELECT 1
                FROM pg_constraint
                WHERE conrelid = 'public.patients'::regclass
                  AND conname =
                      'uq_patients_normalized_name_phone'
            )
        """)
    ).scalar_one()

    if constraint_exists:
        raise RuntimeError(
            "The composite unique constraint already exists."
        )


def migrate():
    """Perform the controlled patient identity migration."""

    with engine.connect() as connection:

        verify_database(connection)

        counts = get_record_counts(connection)

        print("\nCurrent database records:")
        print("Patients:", counts["patients"])
        print("Appointments:", counts["appointments"])
        print("Knowledge chunks:", counts["knowledge_chunks"])

        if counts["patients"] != EXPECTED_PATIENTS:
            raise RuntimeError("Unexpected patient count.")

        if counts["appointments"] != EXPECTED_APPOINTMENTS:
            raise RuntimeError("Unexpected appointment count.")

        if counts["knowledge_chunks"] != EXPECTED_KNOWLEDGE_CHUNKS:
            raise RuntimeError("Unexpected knowledge chunk count.")

        verify_initial_schema(connection)

        # Confirm the expected sequences exist.
        sequences = connection.execute(
            text("""
                SELECT
                    pg_get_serial_sequence(
                        'public.patients', 'id'
                    ) AS patient_sequence,
                    pg_get_serial_sequence(
                        'public.appointments', 'id'
                    ) AS appointment_sequence
            """)
        ).mappings().one()

        if not all(sequences.values()):
            raise RuntimeError(
                "Could not verify both ID sequences."
            )

        print("\nSequences verified:")
        print(sequences["patient_sequence"])
        print(sequences["appointment_sequence"])

        print("\nStarting database migration...")

        connection.commit()

        # All table changes and deletions happen in one transaction.
        with connection.begin():

            # Delete child records before parent records.
            connection.execute(
                text("DELETE FROM public.appointments")
            )

            connection.execute(
                text("DELETE FROM public.patients")
            )

            # Add the new identity column.
            connection.execute(
                text("""
                    ALTER TABLE public.patients
                    ADD COLUMN normalized_name VARCHAR(150) NOT NULL
                """)
            )

            # Prevent duplicate patient identities.
            connection.execute(
                text("""
                    ALTER TABLE public.patients
                    ADD CONSTRAINT
                        uq_patients_normalized_name_phone
                    UNIQUE (normalized_name, phone_number)
                """)
            )

            # Confirm knowledge base remains unchanged.
            knowledge_count = connection.execute(
                text("""
                    SELECT COUNT(*)
                    FROM public.knowledge_chunks
                """)
            ).scalar_one()

            if knowledge_count != EXPECTED_KNOWLEDGE_CHUNKS:
                raise RuntimeError(
                    "Knowledge chunk count changed. "
                    "Rolling back migration."
                )

        # Transaction committed successfully.
        print("\nSchema and record cleanup committed.")

        # Reset sequences after successful transaction.
        connection.execute(
            text("""
                SELECT setval(
                    'public.patients_id_seq',
                    1,
                    false
                )
            """)
        )

        connection.execute(
            text("""
                SELECT setval(
                    'public.appointments_id_seq',
                    1,
                    false
                )
            """)
        )

        connection.commit()

        final_counts = get_record_counts(connection)

        print("\nFinal database counts:")
        print("Patients:", final_counts["patients"])
        print("Appointments:", final_counts["appointments"])
        print("Knowledge chunks:", final_counts["knowledge_chunks"])

        if (
            final_counts["patients"] != 0
            or final_counts["appointments"] != 0
            or final_counts["knowledge_chunks"]
            != EXPECTED_KNOWLEDGE_CHUNKS
        ):
            raise RuntimeError(
                "Final database verification failed."
            )

        print("\nMigration completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Migrate the Neon patient identity schema."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the migration. Without this, only dry-run.",
    )

    args = parser.parse_args()

    if not args.execute:
        print("DRY RUN: No database changes will be made.")

        with engine.connect() as connection:
            verify_database(connection)

            counts = get_record_counts(connection)

            print("Current counts:", dict(counts))

            verify_initial_schema(connection)

            print("Initial schema verification passed.")
            print("Migration is ready for review.")

        return

    print("\nWARNING: This will delete all existing patients")
    print("and appointments from the production database.")

    confirmation = input(
        f"\nType {CONFIRMATION} to continue: "
    )

    if confirmation != CONFIRMATION:
        print("Confirmation did not match. Migration cancelled.")
        sys.exit(1)

    migrate()


if __name__ == "__main__":
    main()
