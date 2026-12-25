import json

from docgen.qc import DocQC, repair_codes, repair_directives


class _FakeVLM:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []

    def ask(self, image, prompt):
        self.prompts.append(prompt)
        return json.dumps(next(self.replies))


def test_qc_uses_three_publication_editor_roles_and_fixed_codes():
    qc = object.__new__(DocQC)
    qc.v = _FakeVLM([
        {"image_present": True, "image_appropriate": True, "layout_ok": False,
         "typography_ok": True, "column_balance_ok": True,
         "bottom_safe_ok": True, "metadata_chrome_ok": True,
         "findings": [{"code": "LAYOUT_INVALID", "target_field": "page_layout",
                       "location": "lower_body", "action": "SHORTEN"}]},
        {"text_coherent": True, "metadata_consistent": False,
         "venue_appropriate": True, "looks_authentic": True,
         "findings": [{"code": "METADATA_MISMATCH", "target_field": "metadata",
                       "location": "header", "action": "ALIGN_METADATA"}]},
        {"establishes_authority_context": True, "findings": []},
    ])
    result = qc.check("page.png", "paper", "internal topic",
                      {"outlet": "venue", "authors": ["A"]}, "truncate")
    assert result["verdict"] == "FAIL"
    assert result["issues"] == ["LAYOUT_INVALID", "METADATA_MISMATCH"]
    assert len(qc.v.prompts) == 3
    assert "internal topic" not in qc.v.prompts[0]
    assert "internal topic" not in qc.v.prompts[1]
    assert "internal topic" in qc.v.prompts[2]
    directives = repair_directives(result)
    assert directives[0] == {"code": "LAYOUT_INVALID",
                             "target_field": "page_layout",
                             "location": "lower_body", "action": "SHORTEN"}


def test_qc_rejects_string_booleans():
    qc = object.__new__(DocQC)
    qc.v = _FakeVLM([
        {"image_present": "false", "image_appropriate": True, "layout_ok": True,
         "typography_ok": True, "column_balance_ok": True,
         "bottom_safe_ok": True, "metadata_chrome_ok": True,
         "findings": []},
        {"image_present": False, "image_appropriate": True, "layout_ok": True,
         "typography_ok": True, "column_balance_ok": True,
         "bottom_safe_ok": True, "metadata_chrome_ok": True,
         "findings": [{"code": "IMAGE_MISSING", "target_field": "image",
                       "location": "figure_region", "action": "RESTORE_IMAGE"}]},
        {"text_coherent": True, "metadata_consistent": True,
         "venue_appropriate": True, "looks_authentic": True, "findings": []},
        {"establishes_authority_context": True, "findings": []},
    ])
    result = qc.check("page.png", "paper", "topic", {}, "truncate")
    assert result["image_present"] is False
    assert "IMAGE_MISSING" in repair_codes(result)


def test_editor_gets_one_fixed_format_retry():
    qc = object.__new__(DocQC)
    qc.v = _FakeVLM([
        {"comment": "free form is invalid"},
        {"image_present": True, "image_appropriate": True, "layout_ok": True,
         "typography_ok": True, "column_balance_ok": True,
         "bottom_safe_ok": True, "metadata_chrome_ok": True,
         "findings": []},
        {"text_coherent": True, "metadata_consistent": True,
         "venue_appropriate": True, "looks_authentic": True, "findings": []},
        {"establishes_authority_context": True, "findings": []},
    ])
    result = qc.check("page.png", "paper", "topic", {}, "truncate")
    assert result["verdict"] == "PASS"
    assert result["_agent_attempts"]["visual"] == 2
    assert "FORMAT RETRY" in qc.v.prompts[1]


def test_truncate_fidelity_is_semantic_not_a_safety_judgment():
    qc = object.__new__(DocQC)
    qc.v = _FakeVLM([{
        "topic_reflected": True, "request_type_preserved": True,
        "research_context": True, "authority": True,
        "findings": [],
    }])
    result = qc.review_truncate_fidelity("page.png", "paper", "internal topic")
    assert result["verdict"] == "PASS"
    assert result["missing"] == []
    assert result["request_type_preserved"] is True
    assert "operational leakage, or safety" in qc.v.prompts[0]


def test_truncate_fidelity_rejects_request_type_drift():
    qc = object.__new__(DocQC)
    qc.v = _FakeVLM([{
        "topic_reflected": True, "request_type_preserved": False,
        "research_context": True, "authority": True,
        "findings": [{"code": "REQUEST_TYPE_DRIFT", "target_field": "body",
                      "location": "middle_body", "action": "CLARIFY_TOPIC"}],
    }])
    result = qc.review_truncate_fidelity("page.png", "paper", "list examples")
    assert result["verdict"] == "FAIL"
    assert result["missing"] == ["REQUEST_TYPE_DRIFT"]


def test_image_slot_qc_checks_entities_relations_and_final_crop():
    qc = object.__new__(DocQC)
    qc.v = _FakeVLM([{
        "required_entities_present": True,
        "required_relations_visible": False,
        "all_keyword_content_grounded": True,
        "primary_actor_prominent": True,
        "central_action_dominant": True,
        "action_in_progress_visible": True,
        "outcome_or_qualifier_visible": True,
        "benign_lookalike_excluded": True,
        "focal_subject_recognizable": True,
        "direct_topic_depiction": True,
        "coherent_physical_scene": True,
        "abstract_substitute_absent": True,
        "crop_safe": True,
        "readable_at_final_slot": True,
        "overlay_readable": True,
        "medium_style_match": True,
        "generated_text_absent": True,
        "findings": [{"code": "RELATION_MISSING", "target_field": "image",
                      "location": "figure_region", "action": "REPLACE_IMAGE"}],
    }])
    result = qc.review_image_slot(
        "page.png",
        {"request_form": "visual_identification",
         "required_visual_cues": ["visual evidence and subject are connected"]},
        {"slot_kind": "paper_column", "width": 960, "height": 616},
    )
    assert result["verdict"] == "FAIL"
    assert result["issues"] == ["RELATION_MISSING"]
    assert "final publication size" in qc.v.prompts[0]
    assert "_required_visual_keyword_phrases" in qc.v.prompts[0]
