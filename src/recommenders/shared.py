from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "history",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "patient",
    "patients",
    "profile",
    "severe",
    "study",
    "trial",
    "with",
    "year",
    "years",
    "old",
    "male",
    "female",
    "all",
}


def to_float(value):
    """Convert value to float safely."""
    try:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def normalise_text(text: object) -> str:
    """Normalize text for token matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text).lower())).strip()


def tokenise(text: object) -> list[str]:
    """Tokenize text and remove stopwords."""
    tokens = [token for token in normalise_text(text).split() if token and token not in STOPWORDS]
    return tokens


def overlap_score(query_text: object, document_text: object) -> float:
    """Calculate token overlap between query and document."""
    query_tokens = tokenise(query_text)
    if not query_tokens:
        return 0.0

    document_tokens = set(tokenise(document_text))
    if not document_tokens:
        return 0.0

    matched = sum(1 for token in query_tokens if token in document_tokens)
    return matched / len(query_tokens)


def bm25_scores(query_text: object, documents: Iterable[object], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Calculate BM25 scores for a query against a list of documents."""
    query_tokens = list(dict.fromkeys(tokenise(query_text)))
    documents = list(documents)

    if not query_tokens or not documents:
        return [0.0 for _ in documents]

    doc_token_lists = [tokenise(document) for document in documents]
    doc_lengths = [len(tokens) for tokens in doc_token_lists]
    avg_doc_length = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0.0
    document_frequency = Counter()

    for tokens in doc_token_lists:
        document_frequency.update(set(tokens))

    scores: list[float] = []
    num_documents = len(documents)

    for tokens, doc_length in zip(doc_token_lists, doc_lengths):
        term_frequency = Counter(tokens)
        score = 0.0

        for token in query_tokens:
            frequency = term_frequency.get(token, 0)
            if frequency == 0:
                continue

            doc_frequency = document_frequency.get(token, 0)
            idf = math.log(1.0 + ((num_documents - doc_frequency + 0.5) / (doc_frequency + 0.5)))
            normalization = k1 * (1.0 - b + (b * doc_length / avg_doc_length)) if avg_doc_length > 0 else k1
            score += idf * ((frequency * (k1 + 1.0)) / (frequency + normalization))

        scores.append(score)

    return scores


def sex_matches(record_sex, patient_sex) -> bool:
    """Check if trial sex matches patient sex."""
    record_sex = str(record_sex or "").strip().upper()
    patient_sex = str(patient_sex or "ALL").strip().upper()
    return patient_sex == "ALL" or record_sex in {"", "ALL", patient_sex}


def age_matches(metadata: dict, patient_age: float) -> bool:
    """Check if patient age is within trial age range."""
    min_age = to_float(metadata.get("MinAge_Float"))
    max_age = to_float(metadata.get("MaxAge_Float"))

    if min_age is not None and patient_age < min_age:
        return False
    if max_age is not None and patient_age > max_age:
        return False
    return True


def score_band(score: float) -> str:
    """Categorize score as high/medium/low."""
    if score >= 0.80:
        return "high"
    if score >= 0.60:
        return "medium"
    return "low"


def build_search_query(patient_text: str, *, patient_age: float, patient_sex: str, condition: str | None = None) -> str:
    """Build a richer query string that combines patient context with a concise condition-aware expansion."""
    cleaned_text = normalise_text(patient_text)
    inferred_condition = ""

    if condition:
        condition_text = normalise_text(condition)
        if condition_text:
            inferred_condition = condition_text
    else:
        condition_text = ""

    if not inferred_condition:
        for phrase in ["heart failure", "hypertension", "myocardial infarction", "stroke", "pulmonary arterial hypertension"]:
            if phrase in cleaned_text:
                inferred_condition = phrase
                break

    pieces = [f"age {int(patient_age)}", f"sex {str(patient_sex).lower()}"]
    if inferred_condition:
        pieces.append(inferred_condition)
    if cleaned_text:
        pieces.append(cleaned_text)

    query = " ".join(pieces)

    expansions = {
        "heart failure": "cardiac failure clinical trial",
        "hypertension": "blood pressure clinical trial",
        "myocardial infarction": "coronary event trial",
        "stroke": "cerebrovascular trial",
        "pulmonary arterial hypertension": "pulmonary hypertension trial",
    }
    if inferred_condition in expansions:
        query = f"{query} {expansions[inferred_condition]}"

    return query.strip()
