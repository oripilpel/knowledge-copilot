import re

STOPWORDS = frozenset(
    (
        "a an and are as at be been but by can could did do does for from had has have how i if in into is it its "
        "me my of on or our should so than that the their them then there these they this to was we were what when "
        "where which who whom why will with would you your am any get need want much many long often"
    ).split(" ")
)

# Letters and digits of any script: \w without the underscore.
_WORD = re.compile(r"[^\W_]+")
_SUFFIX = re.compile(r"(ing|ed|es|s)$")
_CITATION = re.compile(r"\[c([0-9]+)\]")


def content_tokens(text: str) -> list[str]:
    """Lowercased word tokens of any script, without stopwords. Single digits stay: "Sev 1" is not "Sev 2"."""
    return [t for t in _WORD.findall(text.lower()) if (len(t) > 1 or t.isnumeric()) and t not in STOPWORDS]


def stem(token: str) -> str:
    """Crude stem used only by the mock model and mock judge: enough to match "days" with "day"."""
    return _SUFFIX.sub("", token) if len(token) > 4 else token


def build_fts_query(text: str, max_terms: int = 16) -> str:
    """
    Turn free text into a safe FTS5 query: quoted terms joined with OR.
    Quoting keeps user or model text from being parsed as FTS5 syntax.
    """
    return to_fts_query(query_terms(text, max_terms))


def query_terms(text: str, max_terms: int = 16) -> list[str]:
    """The distinct search terms of a question, capped."""
    return list(dict.fromkeys(content_tokens(text)))[:max_terms]


def to_fts_query(terms: list[str]) -> str:
    return " OR ".join(f'"{t}"' for t in terms)


def extract_citation_ids(answer: str) -> list[int]:
    """Chunk ids cited in an answer as [c12], in order of first appearance."""
    return list(dict.fromkeys(int(m) for m in _CITATION.findall(answer)))
