
from app.config import settings


def test_configuration_loaded():
    assert settings.GROQ_API_KEY.get_secret_value()
    assert settings.GEMINI_API_KEY.get_secret_value()
    assert settings.DATABASE_URL.get_secret_value()

    assert settings.EMBEDDING_MODEL == "gemini-embedding-001"
    assert settings.EMBEDDING_DIMENSIONS == 768
    assert settings.APP_ENV == "development"
