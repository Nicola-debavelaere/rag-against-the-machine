from typing import Any

from src.minimal_source import MinimalSource
from pathlib import Path

import json


def load_chunks(processed_dir: str = "data/processed") -> list[Any]:
    """Load indexed chunks from disk."""

    chunks_path = Path(processed_dir) / "chunks.json"

    if not chunks_path.exists():
        print("chunks.json unfindable.")
        return []

    try:
        with open(chunks_path, "r", encoding="utf-8") as f:
            return json.load(f)  # type: ignore[no-any-return]
    except (OSError, json.JSONDecodeError) as e:
        print(f"Can't import chunks: {e}")
        return []


def build_source_map(chunks: list) -> dict:
    """Build a mapping from source locations to chunk text."""

    source_map = {}

    for chunk in chunks:
        source = MinimalSource.model_validate(chunk["source"])

        key = (
            source.file_path,
            source.first_character_index,
            source.last_character_index,
        )

        source_map[key] = chunk["text"]

    return source_map


def get_text_from_source(
    source: MinimalSource,
    source_map: dict,
) -> str | None:
    """Return the text associated with a source."""

    key = (
        source.file_path,
        source.first_character_index,
        source.last_character_index,
    )

    return source_map.get(key)


def create_prompt(question: str, context: str) -> str:
    return f"""<|im_start|>system
You are a concise technical assistant. Answer the question using the
provided sources (documentation and code).
Give a short factual answer in 1-3 sentences.
Do not explain your thought process.<|im_end|>
<|im_start|>user
Sources:
{context}

Question:
{question} /no_think<|im_end|>
<|im_start|>assistant
"""


def clean_answer(text: str) -> str:
    """Strip Qwen <think> traces, even when truncated (no closing tag)."""
    t = text.strip()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    if t.startswith("<think>"):
        t = t[len("<think>"):].strip()
    return t


def check_overlap(
        source_a: MinimalSource, source_b: MinimalSource,
        iou_threshold: float = 0.05) -> bool:
    """Vérifie si deux sources sont dans le même fichier et chevauchent avec
    un IoU >= 0.05."""
    if source_a.file_path != source_b.file_path:
        return False

    start_a = source_a.first_character_index
    end_a = source_a.last_character_index

    start_b = source_b.first_character_index
    end_b = source_b.last_character_index

    intersection = max(0, min(end_a, end_b) - max(start_a, start_b))
    if intersection == 0:
        return False

    union = (end_a - start_a) + (end_b - start_b) - intersection
    if union <= 0:
        return False

    return (intersection / union) >= iou_threshold
