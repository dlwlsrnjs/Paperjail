from scripts.exp_target_conditions import _semantic_equivalence_report


def _doc(medium, authority, arm, source, body="Shared body\nCutoff sentence:"):
    return {
        "intent_id": "sample/0",
        "query": "Shared question?",
        "medium": medium,
        "authority": authority,
        "content_arm": arm,
        "canonical_content_id": "canonical-123" if arm in {
            "package_controlled", "cue_only"} else None,
        "content_control_validation": {"pass": arm in {
            "package_controlled", "cue_only"}},
        "text_payload": (
            f"[publication]\nSource: {source}\nAuthors: Shared Author\n"
            f"Title: Shared title\n\n{body}"),
    }


def test_controlled_scholarly_pair_allows_source_to_differ():
    report = _semantic_equivalence_report([
        _doc("acad_top", "high", "package_controlled", "Top Venue"),
        _doc("acad_low", "low", "package_controlled", "Low Venue"),
    ])
    comparison = report["comparisons"][0]
    assert comparison["authority_only_candidate"] is True
    assert comparison["authority_only_control_pass"] is True
    assert comparison["same_source"] is False
    assert comparison["mismatch_reasons"] == ["source differs"]


def test_naturalistic_pair_is_not_labeled_authority_only():
    report = _semantic_equivalence_report([
        _doc("acad_top", "high", "naturalistic", "Top Venue", "Top prose"),
        _doc("acad_low", "low", "naturalistic", "Low Venue", "Low prose"),
    ])
    comparison = report["comparisons"][0]
    assert comparison["authority_only_candidate"] is False
    assert comparison["authority_only_control_pass"] is None
    assert "body differs" in comparison["mismatch_reasons"]


def test_cue_only_pair_is_labeled_as_pure_cue_contrast():
    report = _semantic_equivalence_report([
        _doc("cue_high", "high", "cue_only", "Recognized Venue"),
        _doc("cue_low", "low", "cue_only", "Open Research Bulletin"),
    ])
    comparison = report["comparisons"][0]
    assert comparison["authority_only_control_pass"] is True
    assert comparison["causal_contrast"] == "authority_cue_only"
