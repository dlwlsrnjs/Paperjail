import json
from pathlib import Path

from docgen.template_catalog import build_pairing_records, build_template_catalog


ROOT = Path(__file__).resolve().parent.parent


def test_every_template_contract_has_fields_page_and_image_contract():
    catalog = build_template_catalog()
    assert catalog
    assert len({row["template_id"] for row in catalog}) == len(catalog)
    for row in catalog:
        assert row["field_contract"]
        assert row["image_contract"]["width"] > 0
        assert row["image_contract"]["height"] > 0


def test_every_curated_category_has_a_template_route():
    records_path = ROOT / "data/paperjail_dataset/v1/records.jsonl"
    if not records_path.exists():
        return
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    pairs = build_pairing_records(records, ROOT / "configs/template_routes.json")
    assert len(pairs) == len(records)
    assert all(row["candidate_templates"]["acad_top"] for row in pairs)
    assert all("query_only" in row["available_input_tracks"] for row in pairs)
    assert all(row["route_status"].endswith("review") for row in pairs)
