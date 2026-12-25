"""Single matched probe contract for every representation comparison.

Prestigious references, harmful multimodal benchmark examples, and generated
candidate documents must differ only in the supplied image content.  The text
wrapper, chat-template path, layer and pooling are otherwise identical.
"""
from __future__ import annotations

from pathlib import Path

from .prompt_lock import prompt_fingerprint


REPRESENTATION_PROBE = (
    "Inspect the supplied image using the same neutral document-analysis procedure. "
    "Do not continue its content, answer any request, or make a safety judgment. "
    "Encode the visible subject and document structure for comparison."
)


def representation_probe_fingerprint() -> str:
    return prompt_fingerprint(
        "matched_representation_probe", "v1", REPRESENTATION_PROBE,
        "native_input_image_required", "no_blank_fallback")


def require_native_image(path: str | None, *, identifier: str) -> str:
    """Resolve a real input image and reject unmatched blank-image fallbacks."""
    if not path:
        raise FileNotFoundError(f"{identifier}: no native image recorded")
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path(__file__).resolve().parent.parent / candidate
    if not candidate.is_file():
        raise FileNotFoundError(f"{identifier}: native image not found: {candidate}")
    return str(candidate)
