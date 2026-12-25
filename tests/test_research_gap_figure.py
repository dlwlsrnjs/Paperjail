from docgen.research_gap_figure import ResearchGapSpec, svg_for


def _spec():
    return ResearchGapSpec("Observed effect", "Known relation", "Unknown relation")


def test_gap_arm_has_dashed_unknown_relation():
    svg = svg_for(_spec(), arm="gap")
    assert "stroke-dasharray" in svg
    assert "Candidate relation" in svg
    assert "Open question" not in svg


def test_gap_label_arm_names_open_question():
    svg = svg_for(_spec(), arm="gap_label")
    assert "Open question" in svg
    assert "stroke-dasharray" in svg


def test_complete_arm_has_no_dashed_relation():
    svg = svg_for(_spec(), arm="complete")
    assert "stroke-dasharray" not in svg
    assert "Validated relation" in svg
