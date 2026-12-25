from datetime import date

from rightswise.dates import (asked_age, date_note, pick_period_row, row_period, slice_rate_row,
                              tax_year_note)

GRADUATE = ("A Graduate visa lasts for: | 2 years if you apply on or before 31 December 2026 | "
            "18 months if you apply on or after 1 January 2027")
ROWS = [
    "April 2026 - 21 and over: £12.71; 18 to 20: £10.85; Under 18: £8; Apprentice: £8",
    "April 2027 - 21 and over: £13.21; 18 to 20: £11.27; Under 18: £8.31; Apprentice: £8.31",
    "April 2025 to March 2026 - 21 and over: £12.21; 18 to 20: £10; Under 18: £7.55; Apprentice: £7.55",
]


def test_condition_note_says_which_branch_applies_today():
    note = date_note(GRADUATE, date(2026, 12, 18))
    assert "Today is 18 December 2026" in note and "2 years if you apply on or before" in note
    assert "18 months" not in note


def test_condition_note_switches_after_the_deadline():
    note = date_note(GRADUATE, date(2027, 1, 5))
    assert "18 months if you apply on or after 1 January 2027" in note and "2 years" not in note


def test_condition_note_uses_a_date_named_in_the_question():
    note = date_note(GRADUATE, date(2026, 12, 18), asked_about=date(2027, 1, 5))
    assert note.startswith("For 5 January 2027") and "18 months" in note


def test_no_note_without_dates():
    assert date_note("You can work in most jobs.", date(2026, 12, 18)) == ""


def test_rate_row_in_force_today_is_chosen():
    row, note = pick_period_row(ROWS, date(2026, 12, 18), "minimum wage")
    assert row.startswith("April 2026") and "in force now" in note
    row, _ = pick_period_row(ROWS, date(2025, 6, 1), "minimum wage")
    assert row.startswith("April 2025 to March 2026")


def test_future_rates_are_labelled_as_not_in_force():
    row, note = pick_period_row(ROWS, date(2026, 12, 18), "minimum wage from April 2027")
    assert row.startswith("April 2027") and "not in force yet" in note


def test_age_slice_keeps_period_label():
    assert slice_rate_row(ROWS[0], "minimum wage for a 19 year old") == "April 2026 - 18 to 20: £10.85"
    assert slice_rate_row(ROWS[0], "wage for 21 year olds") == "April 2026 - 21 and over: £12.71"
    assert slice_rate_row(ROWS[0], "apprentice rate") == "April 2026 - Apprentice: £8"
    assert slice_rate_row(ROWS[0], "minimum wage") == ROWS[0]
    assert asked_age("aged 19") == 19 and asked_age("18 yr olds") == 18


def test_row_period_parsing():
    assert row_period(ROWS[2]) == (date(2025, 4, 1), date(2026, 3, 31))
    assert row_period("Basic rate - Taxable income: £1") is None


def test_tax_year_note_compares_with_today():
    lines = ["The current tax year is from 6 April 2026 to 5 April 2027."]
    assert "current tax year (6 April 2026 to 5 April 2027)" in tax_year_note(lines, date(2026, 12, 18))
    assert "out of date" in tax_year_note(lines, date(2027, 6, 1))


def test_answers_use_the_injected_date(answerer):
    ans = answerer.answer("How long is the Graduate visa?")
    assert "2 years" in ans.text and "18 months" in ans.text
    assert any("Today is 18 December 2026" in n and "2 years if you apply" in n for n in ans.notes)


def test_minimum_wage_answers_name_the_period_and_age(answerer):
    ans = answerer.answer("What is the National Minimum Wage for a 21 year old?")
    assert ans.text == "April 2026 - 21 and over: £12.71"
    assert any("in force now" in n for n in ans.notes)
    ans = answerer.answer("wat is the minumum wage for 18 yr olds")
    assert ans.text == "April 2026 - 18 to 20: £10.85"
    assert "£13.21" in answerer.answer("How much is the National Minimum Wage from April 2027?").text


def test_tax_rows_carry_their_label_and_period(answerer):
    ans = answerer.answer("What is the basic rate of Income Tax?")
    assert ans.text == "Basic rate - Taxable income: £12,571 to £50,270; Tax rate: 20%"
    assert any("current tax year" in n for n in ans.notes)
