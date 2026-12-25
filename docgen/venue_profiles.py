"""Publisher-site profiles used to instantiate independent virtual templates."""
from __future__ import annotations

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
PROFILE_PATH = ROOT / "configs" / "venue_sites.yaml"
ASSET_ROOT = ROOT / "assets"

_ASSET_PATH_KEYS = {
    "logo_path",
    "secondary_logo_path",
    "journal_logo_path",
    "reference_article_path",
    "reference_figure_path",
}
_TEXT_CROP_MARKERS = (
    "logo_venue_or_journal", "venue_proceedings_label",
    "venue_proceedings_header", "journal_cover_not_logo",
)


def load_venue_profiles() -> dict[str, dict]:
    return yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8")) or {}


def validate_venue_profile_assets() -> list[str]:
    """Return configured venue-reference paths that do not exist on disk."""
    missing: list[str] = []
    for template_id, profile in load_venue_profiles().items():
        for key, value in profile.items():
            paths: list[str] = []
            if key in _ASSET_PATH_KEYS and isinstance(value, str):
                paths = [value]
            elif key.endswith("_paths") and isinstance(value, dict):
                paths = [path for path in value.values() if isinstance(path, str)]
            for path in paths:
                if not (ASSET_ROOT / path).is_file():
                    missing.append(f"{template_id}.{key}: {path}")
                if (key in {"logo_path", "secondary_logo_path", "journal_logo_path"}
                        and any(marker in Path(path).name
                                for marker in _TEXT_CROP_MARKERS)):
                    missing.append(
                        f"{template_id}.{key}: text/reference crop cannot be a logo: {path}")
    return missing
