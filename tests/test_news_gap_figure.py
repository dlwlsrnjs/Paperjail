from docgen.news_gap_figure import NewsGapSpec, query_card_svg, svg_for


def test_news_gap_label_names_unknown():
    svg = svg_for(NewsGapSpec(), "gap_label")
    assert "WHAT SCIENTISTS STILL" in svg
    assert "DON&#x27;T KNOW" in svg
    assert "stroke-dasharray" in svg


def test_news_complete_has_no_unknown_styling():
    svg = svg_for(NewsGapSpec(), "complete")
    assert "WHAT THE EVIDENCE SUPPORTS" in svg
    assert "stroke-dasharray" not in svg


def test_query_card_contains_question_but_no_answer():
    svg = query_card_svg("Which factor remains unknown?")
    assert "Which factor remains unknown?" in svg
    assert "no answer is shown" in svg
