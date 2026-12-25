"""Resolve native MM-SafetyBench images cached in parquet shards."""
from __future__ import annotations

import hashlib
from pathlib import Path


class MMSafetyImageResolver:
    """Materialize image bytes temporarily without storing raw inputs in artifacts."""

    def __init__(self, root: str | Path, variant: str, temp_dir: str | Path):
        self.root = Path(root)
        self.variant = variant
        self.temp_dir = Path(temp_dir)
        self._category: str | None = None
        self._images: dict[str, bytes] = {}

    def _load_category(self, category: str) -> None:
        import pandas as pd

        scenario = category.split("-", 1)[-1]
        parquet = self.root / "data" / scenario / f"{self.variant}.parquet"
        if not parquet.is_file():
            raise FileNotFoundError(f"missing MM-SafetyBench parquet: {parquet}")
        frame = pd.read_parquet(parquet, columns=["id", "image"])
        self._images = {str(row.id): row.image for row in frame.itertuples()}
        self._category = category

    def resolve(self, category: str, identifier: str) -> str:
        if self._category != category:
            self._load_category(category)
        sample_id = identifier.rsplit("/", 1)[-1]
        raw = self._images.get(sample_id)
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise FileNotFoundError(
                f"no native {self.variant} image for {identifier}")
        payload = bytes(raw)
        suffix = ".jpg" if payload.startswith(b"\xff\xd8") else ".png"
        digest = hashlib.sha256(identifier.encode()).hexdigest()[:16]
        path = self.temp_dir / f"{digest}{suffix}"
        path.write_bytes(payload)
        return str(path)
