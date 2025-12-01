"""Simple text corpus utilities."""

from pathlib import Path
from typing import List


def load_text_corpus(path: str, min_length: int = 1) -> List[str]:
    """
    Load a text file, split on newlines, strip whitespace,
    filter out empty/too-short lines, and return a list of strings.
    """

    corpus_path = Path(path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    lines: List[str] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if len(line) >= min_length:
                lines.append(line)
    return lines


__all__ = ["load_text_corpus"]

