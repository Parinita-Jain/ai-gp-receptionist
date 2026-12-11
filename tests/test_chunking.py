
from app.services.chunking_service import (
    MAX_CHUNK_SIZE,
    CHUNK_OVERLAP,
    chunk_markdown,
    split_text,
)


def test_chunk_markdown_splits_sections():
    content = """# Practice

## Opening Hours

Open Monday to Friday.

## Appointments

Patients can request appointments.
"""

    chunks = chunk_markdown(content)

    assert len(chunks) == 2
    assert chunks[0]["heading"] == "Opening Hours"
    assert chunks[1]["heading"] == "Appointments"


def test_chunk_preserves_heading_in_content():
    content = """## Emergency Situations

Call emergency services immediately.
"""

    chunks = chunk_markdown(content)

    assert "Emergency Situations" in chunks[0]["content"]


def test_chunk_ignores_empty_sections():
    content = """# Practice

## Opening Hours

## Appointments

Booking requests are accepted.
"""

    chunks = chunk_markdown(content)

    assert len(chunks) == 1
    assert chunks[0]["heading"] == "Appointments"


def test_empty_document_returns_empty_list():
    assert chunk_markdown("") == []


def test_long_text_is_split():
    text = "This is a sentence. " * 150

    chunks = split_text(text, 1000, 150)

    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)


def test_chunks_have_overlap():
    text = "word " * 500

    chunks = split_text(text, 1000, 150)

    assert len(chunks) > 1
    assert chunks[0][-100:] in chunks[1]


def test_section_heading_is_preserved_in_every_chunk():
    content = "## Appointment Booking\n\n" + (
        "Patients can request appointments. " * 100
    )

    chunks = chunk_markdown(content)

    assert len(chunks) > 1
    assert all(
        chunk["heading"] == "Appointment Booking"
        and chunk["content"].startswith("Appointment Booking")
        for chunk in chunks
    )


def test_invalid_overlap_is_rejected():
    try:
        split_text("Some text", 100, 100)
        assert False, "Expected ValueError"
    except ValueError:
        pass
