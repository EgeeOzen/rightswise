"""Topic routing: which GOV.UK page(s) is a question about?

Plain keyword rules, no model. The answerer uses the result to search only the matching
pages, so a Student visa question can no longer be answered from the Skilled Worker page.
"""
from __future__ import annotations

import re

# topic name -> (regular expression on the lower-cased question, documents it points to)
TOPICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "student": (r"\bstudent|\btier 4\b|\bcas\b", ("student-visa",)),
    "graduate": (r"\bgraduat|post[- ]study|\bpost-?graduate visa",
                 ("graduate-visa",)),
    "skilled worker": (r"skilled worker|\bsponsor|\bcos\b|going rate|occupation code|"
                       r"health and care (worker )?visa|salary threshold",
                       ("skilled-worker-visa",)),
    "tax": (r"income tax|personal allowance|tax band|tax[- ]free|(basic|higher|additional) rate|"
            r"tax rate|\btax\b|marriage allowance|trading allowance|savings allowance",
            ("income-tax-rates",)),
    "self assessment": (r"self[- ]assessment|tax return|\bhmrc\b|sole trader|trading allowance",
                        ("self-assessment-tax-returns", "working-for-yourself")),
    "self employed": (r"self[- ]employ|freelanc|work(ing)? for myself|own business",
                      ("self-assessment-tax-returns", "working-for-yourself")),
    "minimum wage": (r"minimum wage|min wage|living wage|\bnmw\b|\bnlw\b|\bwages?\b|apprentice|"
                     r"hourly (rate|pay)|pay per hour",
                     ("national-minimum-wage-rates",)),
    "holiday": (r"holiday|annual leave|paid leave|bank holiday|days off|5\.6 weeks",
                ("holiday-entitlement-rights",)),
    "sick pay": (r"sick pay|\bssp\b|sick leave|off sick|\bsick\b|\bill\b|illness|"
                 r"statutory sick|sickness",
                 ("statutory-sick-pay",)),
    "pension": (r"pension|auto[- ]?enrol|opt out",
                ("workplace-pensions",)),
    "redundancy": (r"redundan|laid off|lay[- ]?off",
                   ("redundancy-your-rights",)),
    "right to work": (r"right to work|right-to-work|share code|prove .{0,20}right|"
                      r"employer.{0,20}check|work check",
                      ("prove-right-to-work", "evisa-share-code")),
    "evisa": (r"\be-?visa|\bbrp\b|biometric residence|\bbrc\b|view and prove|"
              r"online immigration account|ukvi account",
              ("evisa-share-code",)),
    "national insurance": (r"national insurance|\bni\b|\bni number|class [1-4]\b",
                           ("national-insurance",)),
    "healthcare surcharge": (r"healthcare surcharge|health surcharge|\bihs\b|immigration health|\bnhs\b",
                             ("healthcare-immigration-application",)),
}

VISA_TOPICS = ("student", "graduate", "skilled worker")
# "Can I be self-employed on a Graduate visa?" is a visa question, not a tax question
WEAK_WITH_VISA = ("self employed",)
VISA_PAGES = {"student": "Student visa", "graduate": "Graduate visa", "skilled worker": "Skilled Worker visa"}

_VISA_WORD = re.compile(r"\bvisas?\b")
# question shapes that only make sense for one particular visa
_VISA_SPECIFIC = re.compile(
    r"\b(fee|fees|cost|costs|price|how much|how long|how early|apply|applying|application|extend|"
    r"switch|salary|savings|money|documents?|english|decision|partner|wife|husband|children|"
    r"family|dependants?|expires?|expiry|last|lasts|eligib\w+|requirements?|work)\b")


def detect_topics(question: str) -> list[str]:
    """Names of all topics whose keywords occur in the question (several are allowed)."""
    q = question.lower().replace("’", "'")
    return [name for name, (pattern, _) in TOPICS.items() if re.search(pattern, q)]


def topic_docs(topics: list[str]) -> list[str]:
    """Document ids for the given topics, without duplicates."""
    docs: list[str] = []
    if any(t in VISA_TOPICS for t in topics):
        topics = [t for t in topics if t not in WEAK_WITH_VISA]
    for name in topics:
        for doc_id in TOPICS[name][1]:
            if doc_id not in docs:
                docs.append(doc_id)
    return docs


def needs_clarification(question: str, topics: list[str]) -> bool:
    """True for 'How much is the visa fee?' style questions that do not say which visa.

    Only asked when the question mentions a visa, names none of the covered visas and no
    other topic (tax, wages, ...) that could explain what it is about."""
    q = question.lower()
    if topics or not _VISA_WORD.search(q):
        return False
    words = re.findall(r"[a-z]+", q)
    return len(words) <= 2 or bool(_VISA_SPECIFIC.search(q))


CLARIFY_TEXT = (
    "Which visa do you mean? These pages cover the Student visa, the Graduate visa and the "
    "Skilled Worker visa, and the answer is different for each one. "
    "Please add the visa name, for example: \"How much is the Graduate visa application fee?\""
)
