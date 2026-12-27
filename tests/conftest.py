import os

import pytest


TEST_DATABASE_HOST = (
    "ep-sparkling-band-bi5js536-pooler."
    "c-5.ap-southeast-1.aws.neon.tech"
)

TEST_DATABASE_NAME = "neondb"


def pytest_collection_modifyitems(items):
    """Protect database integration tests from accidental execution."""

    integration_items = [
        item for item in items
        if item.get_closest_marker("integration") is not None
    ]

    if not integration_items:
        return

    if os.getenv("RUN_DATABASE_INTEGRATION_TESTS") != "1":
        skip_database = pytest.mark.skip(
            reason=(
                "Database integration tests are disabled. "
                "Set RUN_DATABASE_INTEGRATION_TESTS=1 to enable them."
            )
        )

        for item in integration_items:
            item.add_marker(skip_database)

        return

    from app.database.connection import engine

    if engine.url.host != TEST_DATABASE_HOST:
        pytest.exit(
            "SAFETY STOP: Integration tests can only run "
            "against the dedicated Neon test branch.",
            returncode=2,
        )

    if engine.url.database != TEST_DATABASE_NAME:
        pytest.exit(
            "SAFETY STOP: Unexpected integration database name.",
            returncode=2,
        )