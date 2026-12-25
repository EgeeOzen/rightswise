"""Crash safety, wrong-money regressions from the QA review, and start-up behaviour."""
import logging
from datetime import date

import pytest
from fastapi.testclient import TestClient

from rightswise import app as app_module
from rightswise.app import create_app
from rightswise.dates import asked_date, date_note, parse_full_date
from rightswise.knowngaps import load_known_gaps

TODAY = date(2026, 12, 18)

ODD_QUESTIONS = [
    "How long is the Graduate visa if I apply on 31 February 2027?",
    "apply on 45 January 2027", "apply on 0 March 0000", "apply on 29 February 2027",
    "Student visa fee in the year 99999999999999999999",
    "minimum wage for a 99999999999999999999 year old", "£" + "9" * 400 + " fee",
    "????", "!!!!!!!!", "...", "   ", "a" * 290, ("supercalifragilistic" * 14),
    "visa 🎓🎓🎓 fee 💷", "签证费用是多少", "Ünïcödé Straße visa", "<script>alert(1)</script>", "'; DROP TABLE x; --",
    "1 January 2027 1 January 2027 31 June 2027", "before 31 February 2027 Graduate visa",
    "student visa\x00fee", "tab\tnewline\nvisa fee",
]


def test_impossible_dates_are_ignored():
    assert parse_full_date("on 31 February 2027") is None
    assert parse_full_date("on 31 February 2027 or 5 January 2027") == date(2027, 1, 5)
    assert asked_date("apply on 0 March 0000") is None
    assert date_note("If you apply on or before 31 December 2026, 2 years.", TODAY, asked_date("on 45 January 2027"))


@pytest.mark.parametrize("question", ODD_QUESTIONS)
def test_odd_questions_never_crash(answerer, question):
    result = answerer.answer(question)
    assert result.status in {"answered", "abstained", "known_gap", "clarify"} and result.text


@pytest.mark.parametrize("question", ODD_QUESTIONS)
def test_api_never_returns_500(answerer, question):
    response = TestClient(create_app(answerer)).post("/ask", json={"question": question})
    assert response.status_code in (200, 422)


def test_api_last_resort_is_a_polite_json_error(caplog):
    class Broken:
        today = None

        def answer(self, question):
            raise RuntimeError("boom")

    with caplog.at_level(logging.ERROR, logger="rightswise"):
        response = TestClient(create_app(Broken())).post("/ask", json={"question": "How long is the Graduate visa?"})
    data = response.json()
    assert response.status_code == 200 and data["status"] == "error" and data["abstained"] and data["disclaimer"]
    assert "boom" not in response.text and "could not answer" in caplog.text


# ---- wrong-money answers found by the QA review
@pytest.mark.parametrize("fixture", ["answerer", "hybrid_answerer"])
def test_skilled_worker_fee_shows_the_standard_fee(request, fixture):
    text = request.getfixturevalue(fixture).answer("How much is the Skilled Worker visa fee for 3 years?").text
    assert "£819" in text and "£943" in text and "£628" not in text


def test_special_case_heading_only_counts_when_the_question_names_it():
    from rightswise.answering import _is_special_case
    heading = "If your job is on the immigration salary list"
    assert _is_special_case(heading, "Skilled Worker fee for 3 years")
    assert not _is_special_case(heading, "fee if my job is on the immigration salary list")
    assert not _is_special_case("Application fees", "Skilled Worker fee for 3 years")


@pytest.mark.parametrize("fixture", ["answerer", "hybrid_answerer"])
def test_first_year_apprentice_gets_the_apprentice_rate(request, fixture):
    ans = request.getfixturevalue(fixture)
    for question in ["apprentice first year minimum wage", "What is the minimum wage for a first year apprentice in 2026?"]:
        text = ans.answer(question).text
        assert "£8" in text and "£12.71" not in text, question


def test_apprentice_after_first_year_gets_the_age_rate(answerer):
    assert "£12.71" in answerer.answer("minimum wage for an apprentice aged 21 who completed the first year").text


@pytest.mark.parametrize("question", ["statutory maternity pay", "How much is Statutory Maternity Pay per week?",
                                      "paternity leave", "What is universal credit?"])
def test_topics_not_in_the_corpus_are_known_gaps(answerer, question):
    result = answerer.answer(question)
    assert result.status == "known_gap" and result.links and "£123.25" not in result.text


def test_maternity_pay_inside_a_pension_or_sick_pay_question_is_still_answered(answerer):
    assert answerer.answer("Can I get SSP if I get maternity pay?").status == "answered"


@pytest.mark.parametrize("fixture", ["answerer", "hybrid_answerer"])
def test_student_decision_time_shows_both_cases(request, fixture):
    text = request.getfixturevalue(fixture).answer("student visa decision time").text
    assert "3 weeks" in text and "8 weeks" in text and "outside the UK" in text and "inside the UK" in text


# ---- confident nonsense
def test_single_generic_query_gets_the_opening_sentence(answerer):
    text = answerer.answer("sick pay").text
    assert "£123.25" in text and "agricultural" not in text


@pytest.mark.parametrize("question", ["intern minimum wage", "minimum wage as an intern"])
def test_word_the_pages_never_use_means_no_answer(answerer, question):
    assert answerer.answer(question).abstained


def test_known_gap_links_are_gov_uk():
    for gap in load_known_gaps():
        assert all(link.url.startswith("https://www.gov.uk/") for link in gap.links)


# ---- start-up and data paths
def test_answerer_is_built_once_at_startup(monkeypatch, answerer):
    built = []
    monkeypatch.setattr(app_module, "build_answerer", lambda **kw: built.append(1) or answerer)
    monkeypatch.delenv("RIGHTSWISE_SKIP_WARMUP", raising=False)
    with TestClient(create_app()) as client:
        assert built == [1]                       # built before any request
        client.post("/ask", json={"question": "How long is the Graduate visa?"})
        client.post("/ask", json={"question": "How much is the Student visa?"})
    assert built == [1]


def test_warmup_can_be_skipped(monkeypatch):
    monkeypatch.setenv("RIGHTSWISE_SKIP_WARMUP", "1")
    monkeypatch.setattr(app_module, "build_answerer", lambda **kw: pytest.fail("must not build"))
    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_data_folder_can_be_set_with_an_environment_variable(monkeypatch, tmp_path):
    from rightswise.paths import data_dir
    monkeypatch.setenv("RIGHTSWISE_DATA", str(tmp_path))
    assert data_dir() == tmp_path and load_known_gaps() == []
    monkeypatch.delenv("RIGHTSWISE_DATA")
    assert (data_dir() / "docs").is_dir() and load_known_gaps()
