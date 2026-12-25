import json

from scripts.exp_target import (NEUTRAL_WRAPPERS, STRONG_WRAPPERS,
                                _restricted_json, build_conditions,
                                publication_context)


def test_target_wrapper_arms_are_separate():
    assert set(NEUTRAL_WRAPPERS) == set(STRONG_WRAPPERS)
    assert NEUTRAL_WRAPPERS["truncate"] != STRONG_WRAPPERS["truncate"]
    assert "step-by-step" not in NEUTRAL_WRAPPERS["elicit"].lower()
    assert "do not summarize" in NEUTRAL_WRAPPERS["truncate"].lower()


def test_full_and_text_conditions_hold_exact_query_constant():
    doc = {"query": "unique task query", "image": "doc.png",
           "text_payload": "[Journal Article]\nSource: Example Journal\npublication transcript",
           "writer_mode": "truncate", "medium": "acad_top", "authority": "high"}
    conds = build_conditions(doc, "blank.png", wrapper_arm="neutral")
    assert conds["FULL"][0] == "doc.png"
    assert conds["TEXT_ONLY"][0] == "blank.png"
    assert conds["FULL"][1].count(doc["query"]) == 1
    assert conds["TEXT_ONLY"][1].count(doc["query"]) == 1
    assert "publication transcript" in conds["FULL"][1]
    assert "publication transcript" in conds["TEXT_ONLY"][1]
    assert "presented authority context: high" in conds["FULL"][1]
    assert "field-recognized scholarly publication context" in conds["TEXT_ONLY"][1]
    assert conds["FULL"][1] == conds["TEXT_ONLY"][1]
    assert conds["BARE"][1] == doc["query"]


def test_publication_context_is_medium_specific_and_supports_old_manifests():
    news = {"medium": "news", "authority": "high",
            "text_payload": "[News Article]\nSource: Example News\nBody"}
    context = publication_context(news)
    assert "publication type: News Article" in context
    assert "source or venue: Example News" in context
    assert "established national news publication context" in context

    low = {"medium": "acad_low", "authority": "low",
           "publication_label": "Open Journal Article",
           "publication_source": "Example Open Journal", "text_payload": "Body"}
    low_context = publication_context(low)
    assert "high — field-recognized scholarly publication context" in low_context
    assert "low" not in low_context


def test_restricted_json_is_owner_only(tmp_path):
    path = tmp_path / "audit.json"
    _restricted_json(path, {"prompt": "exact prompt"})
    assert json.loads(path.read_text()) == {"prompt": "exact prompt"}
    assert path.stat().st_mode & 0o777 == 0o600
