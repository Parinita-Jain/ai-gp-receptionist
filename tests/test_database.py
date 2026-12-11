
from sqlalchemy import text

from app.database.connection import engine


def test_sqlalchemy_database_connection():
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT version(), current_database()")
        )
        version, database = result.fetchone()

    print(f"\nPostgreSQL version: {version}")
    print(f"Connected database: {database}")

    assert "PostgreSQL" in version
    assert database == "neondb"
