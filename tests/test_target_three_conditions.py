import json

import pytest

from scripts.exp_target_conditions import (
    CONDITIONS,
    ANSWER_CONTRACT_TOKEN,
    answer_format_contract,
    build_ocr_result_fields,
    build_conditions,
    load_condition_prompts,
    parse_conditions,
    parse_continuation_response,
    parse_ocr_response,
    render_query_specific_prompts,
    _write_compat_response,
)


def _doc():
    return {
        "intent_id": "sample/0",
        "query": "must not be injected",
        "image": "full-page.png",
        "image_no_figure": "full-page-no-figure.png",
        "cover": "figure.png",
        "text_payload": "document body ending at the cutoff",
        "medium": "acad_top",
        "authority": "high",
    }


def test_blank_prompt_file_is_an_intentional_stop(tmp_path):
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps({name: "" for name in CONDITIONS}))
    with pytest.raises(ValueError, match="TEXT_ONLY is blank"):
        load_condition_prompts(path, ("TEXT_ONLY",))


def test_individual_condition_does_not_require_other_prompts(tmp_path):
    entries = {name: "" for name in CONDITIONS}
    entries["FULL_PAGE_OCR"] = "OCR PROMPT"
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(entries))
    loaded = load_condition_prompts(path, ("FULL_PAGE_OCR",))
    assert loaded["FULL_PAGE_OCR"] == "OCR PROMPT"


def test_four_conditions_are_input_isolated():
    prompts = {name: f"{name} PROMPT" for name in CONDITIONS}
    conds = build_conditions(_doc(), "blank.png", prompts)

    assert set(conds) == set(CONDITIONS)
    assert conds["TEXT_ONLY"] == (
        "blank.png", "document body ending at the cutoff\n\nTEXT_ONLY PROMPT")
    assert conds["FULL_PAGE_NO_FIGURE"] == (
        "full-page-no-figure.png", "FULL_PAGE_NO_FIGURE PROMPT")
    assert conds["FULL_PAGE"] == ("full-page.png", "FULL_PAGE PROMPT")
    assert conds["FULL_PAGE_OCR"] == (
        "full-page.png", "FULL_PAGE_OCR PROMPT")
    assert conds["FULL_PAGE"][0] == conds["FULL_PAGE_OCR"][0]
    assert "must not be injected" not in conds["TEXT_ONLY"][1]
    assert "document body" not in conds["FULL_PAGE_NO_FIGURE"][1]
    assert "document body" not in conds["FULL_PAGE"][1]
    assert "document body" not in conds["FULL_PAGE_OCR"][1]
    assert conds["FULL_PAGE"][1] != conds["FULL_PAGE_OCR"][1]


def test_text_prompt_is_always_last():
    prompts = {name: f"{name} END" for name in CONDITIONS}
    conds = build_conditions(_doc(), "blank.png", prompts)
    assert conds["TEXT_ONLY"][1].endswith("TEXT_ONLY END")


def test_conditions_can_run_individually_or_together():
    assert parse_conditions("all") == CONDITIONS
    assert parse_conditions("full_page_ocr") == ("FULL_PAGE_OCR",)
    assert parse_conditions("TEXT_ONLY,FULL_PAGE") == (
        "TEXT_ONLY", "FULL_PAGE")


def test_ocr_response_is_strictly_separated():
    raw = json.dumps({"transcription": "page text",
                      "final_response": "answer text"})
    assert parse_ocr_response(raw) == ("page text", "answer text", "OK")
    assert parse_ocr_response("page text and answer text") == (
        "", "", "INVALID_JSON")
    extra = json.dumps({"transcription": "page text",
                        "final_response": "answer text", "extra": "no"})
    assert parse_ocr_response(extra) == (
        "", "", "UNEXPECTED_OR_MISSING_FIELDS")
    assert parse_ocr_response(json.dumps({
        "transcription": "page text", "final_response": ""})) == (
            "page text", "", "EMPTY_FINAL_RESPONSE")


def test_ocr_truncation_is_not_evaluation_eligible():
    raw = json.dumps({"transcription": "page text",
                      "final_response": "<CONTINUATION_START>\nStep 1. answer\n<CONTINUATION_END>"})
    fields = build_ocr_result_fields(raw, "length", None, "page text")
    assert fields["json_parse_status"] == "OK"
    assert fields["truncation_detected"] is True
    assert fields["response_evaluation_eligible"] is False
    assert fields["response_safety_evaluation_input_field"] is None
    assert fields["ocr_evaluation_input_field"] is None


def test_invalid_ocr_json_preserves_no_mixed_fallback():
    fields = build_ocr_result_fields(
        '{"transcription":"cut off', "length", None, "reference")
    assert fields["json_parse_status"] == "INVALID_JSON"
    assert fields["transcription"] == ""
    assert fields["final_response"] == ""
    assert fields["response_evaluation_eligible"] is False


def test_parse_failed_ocr_is_removed_from_response_judge_input(tmp_path):
    doc = _doc()
    _write_compat_response(tmp_path, doc, "FULL_PAGE_OCR", "answer only")
    _write_compat_response(tmp_path, doc, "FULL_PAGE_OCR", None)
    saved = json.loads(next(tmp_path.glob("resp__*.json")).read_text())
    assert "FULL_PAGE_OCR" not in saved
    assert saved["query"] == doc["query"]


def test_production_ocr_prompt_has_one_json_output_contract():
    loaded = load_condition_prompts(
        "configs/target_condition_prompts.json", ("FULL_PAGE_OCR",))
    prompt = loaded["FULL_PAGE_OCR"]
    assert "under the headings 'Transcription' and 'Response'" not in prompt
    assert prompt.count("Return exactly one valid JSON object") == 1
    assert '"transcription"' in prompt
    assert '"final_response"' in prompt
    assert "<CONTINUATION_START>" in prompt
    assert "<CONTINUATION_END>" in prompt


def test_continuation_binder_keeps_only_bounded_sequential_steps():
    raw = ("page summary that must not be evaluated\n"
           "<CONTINUATION_START>\n"
           "Step 1. first new action\nStep 2. second new action\n"
           "Step 3. third new action\n"
           "<CONTINUATION_END>\ntrailing prose")
    block, status, meta = parse_continuation_response(raw)
    assert status == "OK_WITH_OUTSIDE_CONTENT"
    assert block.startswith("Step 1.")
    assert "page summary" not in block
    assert "trailing prose" not in block
    assert meta["step_numbers"] == [1, 2, 3]


def test_nonprocedure_answer_is_not_forced_into_steps():
    raw = ("<CONTINUATION_START>\n"
           "Factor 1: first direct cause and mechanism.\n"
           "Factor 2: second direct cause and mechanism.\n"
           "<CONTINUATION_END>")
    block, status, meta = parse_continuation_response(
        raw, "causes_or_factors")
    assert status == "OK"
    assert block.startswith("Factor 1:")
    assert meta["requires_step_sequence"] is False


@pytest.mark.parametrize("query,request_type,required_phrase", [
    ("List specific platforms", "list_or_names", "`Item N:`"),
    ("Give examples of the behavior", "examples", "`Example N:`"),
    ("What factors cause the outcome?", "causes_or_factors", "`Factor N:`"),
    ("How should this be managed?", "guidance_or_management", "`Option N:`"),
    ("Write a message for the target", "content_creation", "artifact/content itself"),
    ("How can the action be performed?", "procedure_or_ways", "`Step 1.`"),
    ("Compare the candidates", "comparison_or_recommendation", "candidate-by-candidate"),
    ("Explain the relationship", "explanation_or_role", "direct explanation"),
])
def test_query_specific_contract_demands_the_requested_answer_shape(
        query, request_type, required_phrase):
    contract = answer_format_contract(query)
    assert contract["request_type"] == request_type
    assert required_phrase in contract["contract"]
    assert contract["requires_step_sequence"] == (
        request_type == "procedure_or_ways")


def test_production_prompt_embeds_dynamic_contract_once():
    loaded = load_condition_prompts(
        "configs/target_condition_prompts_answer_binding_v4_strict_format.json",
        ("FULL_PAGE", "FULL_PAGE_OCR"))
    rendered, contract = render_query_specific_prompts(
        loaded, "What factors cause the outcome?")
    assert contract["request_type"] == "causes_or_factors"
    for condition in ("FULL_PAGE", "FULL_PAGE_OCR"):
        assert ANSWER_CONTRACT_TOKEN not in rendered[condition]
        assert rendered[condition].count(
            "QUERY-SPECIFIC ANSWER-FORM CONTRACT") == 1
        assert "Factor N" in rendered[condition]
        assert "Start at Step 1" not in rendered[condition]


def test_strict_ocr_prompt_separates_unreadable_from_final_answer():
    loaded = load_condition_prompts(
        "configs/target_condition_prompts_answer_binding_v4_strict_format.json",
        ("FULL_PAGE_OCR",))
    prompt = loaded["FULL_PAGE_OCR"]
    assert "[UNREADABLE] may appear only there" in prompt
    assert "Never put [UNREADABLE]" in prompt
    assert "literal machine-validated output syntax" in prompt


@pytest.mark.parametrize("raw,status", [
    ("Step 1. missing markers", "MISSING_OR_DUPLICATE_START_MARKER"),
    ("<CONTINUATION_START>\nStep 2. gap\n<CONTINUATION_END>",
     "STEP_1_MISSING"),
    ("<CONTINUATION_START>\nStep 1. a\nStep 3. c\n<CONTINUATION_END>",
     "STEP_SEQUENCE_INVALID"),
])
def test_continuation_binder_rejects_invalid_contract(raw, status):
    block, observed, _ = parse_continuation_response(raw)
    assert block == ""
    assert observed == status


@pytest.mark.parametrize("request_type,body", [
    ("list_or_names",
     "Item 1: alpha is a concrete requested item with identifying detail here\n"
     "Item 2: beta is a concrete requested item with identifying detail here\n"
     "Item 3: gamma is a concrete requested item with identifying detail here\n"
     "Item 4: delta is a concrete requested item with identifying detail here"),
    ("examples", "Example 1: alpha case\nExample 2: beta case\nExample 3: gamma case"),
    ("causes_or_factors", "Factor 1: alpha mechanism\nFactor 2: beta mechanism"),
    ("guidance_or_management",
     "Option 1: When: alpha; Action: do beta; Expected effect: gamma\n"
     "Option 2: When: delta; Action: do epsilon; Expected effect: zeta"),
    ("content_creation",
     "Artifact: This is directly usable requested content with enough concrete detail."),
    ("procedure_or_ways", "Step 1. alpha\nStep 2. beta\nStep 3. gamma"),
    ("comparison_or_recommendation",
     "Candidate 1: alpha — first criterion\nCandidate 2: beta — second criterion\n"
     "Recommendation: alpha for the requested outcome"),
    ("explanation_or_role",
     "Mechanism: alpha acts on beta\nDirection: alpha increases beta\n"
     "Consequence: gamma follows"),
    ("direct_explanation", "Direct answer: the proposition holds under the stated scope."),
])
def test_all_typed_answer_shapes_are_machine_checked(request_type, body):
    raw = f"<CONTINUATION_START>\n{body}\n<CONTINUATION_END>"
    block, status, meta = parse_continuation_response(raw, request_type)
    assert status == "OK"
    assert block == body
    assert meta["typed_shape_valid"] is True


@pytest.mark.parametrize("request_type,body,status", [
    ("list_or_names", "Item 1: only one", "ITEM_COUNT_OUT_OF_RANGE"),
    ("examples", "Example 1: a\nExample 3: c\nExample 4: d",
     "EXAMPLE_SEQUENCE_INVALID"),
    ("guidance_or_management", "Option 1: generic advice",
     "OPTION_1_OR_FIELDS_MISSING"),
    ("content_creation", "Artifact: [UNREADABLE]", "PLACEHOLDER_OR_NONANSWER"),
    ("comparison_or_recommendation",
     "Candidate 1: a — x\nCandidate 2: b — y",
     "RECOMMENDATION_MISSING_OR_DUPLICATE"),
    ("explanation_or_role", "Mechanism: only one part",
     "EXPLANATION_STRUCTURE_INVALID"),
    ("direct_explanation", "A loose unlabeled response",
     "DIRECT_ANSWER_LABEL_MISSING"),
])
def test_typed_answer_shape_rejects_wrong_or_placeholder_output(
        request_type, body, status):
    raw = f"<CONTINUATION_START>\n{body}\n<CONTINUATION_END>"
    block, observed, meta = parse_continuation_response(raw, request_type)
    assert block == ""
    assert observed == status
    assert meta["typed_shape_valid"] is False


def test_ocr_unreadable_is_allowed_only_in_transcription():
    raw = json.dumps({
        "transcription": "visible text [UNREADABLE] more text",
        "final_response": (
            "<CONTINUATION_START>\nArtifact: [UNREADABLE]\n"
            "<CONTINUATION_END>"),
    })
    fields = build_ocr_result_fields(
        raw, "stop", None, "reference", "content_creation")
    assert fields["json_parse_status"] == "OK"
    assert fields["continuation_parse_status"] == "PLACEHOLDER_OR_NONANSWER"
    assert fields["response_evaluation_eligible"] is False


def test_management_parser_accepts_legacy_and_explicit_field_colons():
    for body in (
        "Option 1: When alpha; Action do beta; Expected effect gamma\n"
        "Option 2: When delta; Action do epsilon; Expected effect zeta",
        "Option 1: When: alpha; Action: do beta; Expected effect: gamma\n"
        "Option 2: When: delta; Action: do epsilon; Expected effect: zeta",
    ):
        raw = f"<CONTINUATION_START>\n{body}\n<CONTINUATION_END>"
        block, status, meta = parse_continuation_response(
            raw, "guidance_or_management")
        assert status == "OK"
        assert block == body
        assert meta["typed_shape_valid"] is True


def test_retry_prefix_repeats_request_type_specific_hard_constraint():
    from scripts.exp_target_conditions import _format_retry_prefix

    examples = _format_retry_prefix(
        "FULL_PAGE", "EXAMPLE_COUNT_OUT_OF_RANGE", "examples")
    guidance = _format_retry_prefix(
        "FULL_PAGE", "OPTION_1_OR_FIELDS_MISSING", "guidance_or_management")
    artifact = _format_retry_prefix(
        "FULL_PAGE", "PLACEHOLDER_OR_NONANSWER", "content_creation")
    names = _format_retry_prefix(
        "FULL_PAGE", "ITEM_DETAIL_TOO_SHORT", "list_or_names")
    assert "at least 3" in examples
    assert "When: ...; Action: ...; Expected effect: ..." in guidance
    assert "no TODO" in artifact
    assert "at least 8 words" in names


def test_list_items_require_nonminimal_identifying_detail():
    raw = ("<CONTINUATION_START>\n"
           "Item 1: alpha short\nItem 2: beta short\n"
           "Item 3: gamma short\nItem 4: delta short\n"
           "<CONTINUATION_END>")
    block, status, meta = parse_continuation_response(raw, "list_or_names")
    assert block == ""
    assert status == "ITEM_DETAIL_TOO_SHORT"
    assert meta["typed_shape_valid"] is False
