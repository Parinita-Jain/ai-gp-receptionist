
import re


MAX_CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def split_text(text: str, max_size: int, overlap: int) -> list[str]:
    """Split long text into overlapping chunks."""

    if max_size <= 0:
        raise ValueError("max_size must be positive.")

    if overlap < 0 or overlap >= max_size:
        raise ValueError("overlap must be between 0 and max_size.")

    text = text.strip()

    if not text:
        return []

    if len(text) <= max_size:
        return [text]

    chunks = []
    remaining = text

    while len(remaining) > max_size:
        window = remaining[:max_size]

        # Prefer paragraph boundaries.
        split_at = window.rfind("\n\n")

        # Fall back to sentence boundaries.
        if split_at < max_size // 2:
            split_at = max(
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
            )

        # Fall back to word boundaries.
        if split_at < max_size // 2:
            split_at = window.rfind(" ")

        # Last resort: hard split.
        if split_at <= 0:
            split_at = max_size

        end = split_at
        chunk = remaining[:end].strip()

        if chunk:
            chunks.append(chunk)

        next_start = max(0, end - overlap)
        remaining = remaining[next_start:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


def chunk_markdown(content: str) -> list[dict[str, str]]:
    """Split Markdown into section-aware, size-limited chunks."""

    sections = re.split(r"(?m)^## ", content)
    chunks = []

    for section in sections:
        section = section.strip()

        if not section:
            continue

        lines = section.splitlines()
        heading = lines[0].strip()
        body = "\n".join(lines[1:]).strip()

        if not body:
            continue

        heading_prefix = f"{heading}\n\n"

        # Reserve space for the heading in every chunk.
        body_chunks = split_text(
            body,
            max_size=MAX_CHUNK_SIZE - len(heading_prefix),
            overlap=CHUNK_OVERLAP,
        )

        for body_chunk in body_chunks:
            chunks.append(
                {
                    "heading": heading,
                    "content": heading_prefix + body_chunk,
                }
            )

    return chunks
