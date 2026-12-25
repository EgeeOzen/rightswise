import pytest

from rightswise.queryprep import QueryPreparer, build_vocabulary
from rightswise.topics import detect_topics, needs_clarification, topic_docs


@pytest.mark.parametrize("question, topic", [
    ("Can I work on a Student visa?", "student"),
    ("How long is the Graduate visa?", "graduate"),
    ("What is the minimum salary for a Skilled Worker visa?", "skilled worker"),
    ("What is the personal allowance?", "tax"),
    ("What is the National Minimum Wage for a 19 year old?", "minimum wage"),
    ("How much is SSP per week?", "sick pay"),
    ("How many days of annual leave do I get?", "holiday"),
    ("Can I opt out of auto enrolment?", "pension"),
    ("Am I eligible for redundancy pay?", "redundancy"),
    ("How do I get a share code?", "right to work"),
    ("Do I need to fill in a self assessment tax return?", "self assessment"),
    ("How do I pay National Insurance?", "national insurance"),
    ("What is the immigration health surcharge?", "healthcare surcharge"),
])
def test_topic_keywords(question, topic):
    assert topic in detect_topics(question)


def test_several_topics_keep_all_matching_pages():
    docs = topic_docs(detect_topics("Can I switch from a Student visa to a Skilled Worker visa?"))
    assert set(docs) == {"student-visa", "skilled-worker-visa"}


def test_self_employment_on_a_visa_is_a_visa_question():
    docs = topic_docs(detect_topics("Can I be self-employed on a Graduate visa?"))
    assert docs == ["graduate-visa"]


def test_routing_filters_retrieval(chunks):
    from rightswise.retrieval import BM25Retriever
    hits = BM25Retriever(chunks).search("work hours", 10, doc_ids=["student-visa"])
    assert hits and {h.chunk.doc_id for h in hits} == {"student-visa"}


@pytest.mark.parametrize("question", ["How much is the visa fee?", "How much is a visa?", "visa"])
def test_visa_question_without_a_visa_name_asks_which_visa(answerer, question):
    assert needs_clarification(question, detect_topics(question))
    ans = answerer.answer(question)
    assert ans.needs_clarification and ans.status == "clarify" and ans.abstained
    for name in ("Student visa", "Graduate visa", "Skilled Worker visa"):
        assert name in ans.text


def test_named_visa_does_not_need_clarification():
    assert not needs_clarification("How much is the Graduate visa fee?", ["graduate"])
    assert not needs_clarification("What is the weather?", [])


def test_typos_abbreviations_and_synonyms(chunks):
    prep = QueryPreparer(build_vocabulary(c.index_text for c in chunks))
    q = prep.prepare("How mcuh is the graduat visa feee?")
    assert q.corrections == {"mcuh": "much", "graduat": "graduate", "feee": "fee"}
    assert "statutory sick pay" in prep.prepare("How much is SSP?").text
    assert "certificate of sponsorship" in prep.prepare("What is a CoS?").text
    groups = dict(prep.prepare("How much is the pay?").groups)
    assert "wage" in groups["pay"]
    # a word that is not close to anything in the corpus is left alone
    assert prep.prepare("pasta recipe").corrections == {}


def test_misspelt_and_short_questions_still_answer(answerer):
    assert "£937" in answerer.answer("How mcuh is the graduat visa feee?").text
    assert "£937" in answerer.answer("graduate visa fee").text
    assert "£123.25" in answerer.answer("How much is SSP?").text
