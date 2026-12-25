import re

from rightswise.passages import LIST_JOINER, drop_repeated_sentences, split_units


def test_list_items_keep_their_header_even_across_chunks():
    lines = ["Something else.", "You cannot:", "claim benefits", "be self-employed", "Next paragraph."]
    units = split_units(lines)
    assert units[1].text == "You cannot: | claim benefits | be self-employed"
    assert units[1].kind == "list" and units[2].text == "Next paragraph."


def test_headings_are_context_not_answers():
    units = split_units(["How long you can stay", "You can stay for 5 years."])
    assert [u.text for u in units] == ["You can stay for 5 years."]
    assert units[0].context == "How long you can stay"


def test_table_row_is_one_passage():
    units = split_units(["April 2026 - 21 and over: £12.71; 18 to 20: £10.85"])
    assert units[0].kind == "row"


def test_repeated_sentences_are_dropped():
    parts = drop_repeated_sentences(["You must apply online. Pay the fee.", "Pay the fee. Wait."])
    assert parts == ["You must apply online. Pay the fee.", "Wait."]


def test_answers_are_never_a_heading_or_a_bare_bullet(chunks, answerer):
    for q in ["Can I be self-employed on a Student visa?", "How long is the Graduate visa?",
              "Can I opt out of my workplace pension?", "What is the Personal Allowance?",
              "What can I do on a Graduate visa?", "How much is Statutory Sick Pay per week?"]:
        ans = answerer.answer(q)
        for passage in ans.text.splitlines():
            first = passage.split(LIST_JOINER)[0]
            assert re.search(r"[.:!?%\d)]$|£", first), (q, passage)      # not a bare heading
            assert not first[:1].islower(), (q, passage)                 # not a bare bullet
