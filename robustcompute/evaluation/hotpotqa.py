import re
import string

from collections import Counter

def normalize_answer(text: str) -> str:
    """
    Normalize a HotpotQA answer for exact-match evaluation.
    """

    def remove_articles(value: str) -> str:
        return re.sub(
            r"\b(a|an|the)\b",
            " ",
            value,
        )

    def remove_punctuation(value: str) -> str:
        return "".join(
            char
            for char in value
            if char not in string.punctuation
        )

    def normalize_whitespace(value: str) -> str:
        return " ".join(
            value.split()
        )

    text = text.lower()
    text = remove_punctuation(text)
    text = remove_articles(text)
    text = normalize_whitespace(text)

    return text

def extract_final_answer(
    text: str,
) -> str:

    match = re.search(
        r"FINAL_ANSWER\s*:\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1).strip()

    return text.strip()

def score_hotpotqa(
    predicted_answer: str,
    ground_truth: str,
) -> float:

    predicted = normalize_answer(
        extract_final_answer(
            predicted_answer
        )
    )

    truth = normalize_answer(
        ground_truth
    )

    return float(
        predicted == truth
    )

def supporting_title_recall(
    retrieved_titles: list[str],
    supporting_facts: dict,
) -> tuple[float, list[str], list[str]]:

    gold_titles = list(
        dict.fromkeys(
            supporting_facts["title"]
        )
    )

    retrieved_set = {
        title.strip().lower()
        for title in retrieved_titles
    }

    matched = [
        title
        for title in gold_titles
        if title.strip().lower()
        in retrieved_set
    ]

    missed = [
        title
        for title in gold_titles
        if title.strip().lower()
        not in retrieved_set
    ]

    if not gold_titles:
        return 1.0, matched, missed

    recall = (
        len(matched)
        / len(gold_titles)
    )

    return recall, matched, missed

def token_f1_hotpotqa(
    predicted_answer: str,
    ground_truth: str,
) -> float:
    """
    Token-level F1 between normalized prediction and ground truth.

    Exact match remains the primary HotpotQA metric.
    This provides a softer secondary quality signal.
    """

    predicted = normalize_answer(
        extract_final_answer(predicted_answer)
    )

    truth = normalize_answer(
        ground_truth
    )

    predicted_tokens = predicted.split()
    truth_tokens = truth.split()

    # Both empty
    if not predicted_tokens and not truth_tokens:
        return 1.0

    # Only one empty
    if not predicted_tokens or not truth_tokens:
        return 0.0

    common = (
        Counter(predicted_tokens)
        & Counter(truth_tokens)
    )

    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = (
        num_same / len(predicted_tokens)
    )

    recall = (
        num_same / len(truth_tokens)
    )

    return (
        2 * precision * recall
        / (precision + recall)
    )