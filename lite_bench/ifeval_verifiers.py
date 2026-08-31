"""Strict IFEval verifiers compatible with the official dataset schema.

The dataset stores the instruction arguments alongside every prompt.  These
functions deliberately use those argument names and strict semantics so that a
score can be compared with IFEval's strict prompt-level metric.
"""

from __future__ import annotations

import json
import re
import string
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langdetect import DetectorFactory, LangDetectException, detect

# langdetect is non-deterministic unless seeded; fix the seed so identical
# responses always verify identically.
DetectorFactory.seed = 0


def _as_item_list(value: Any) -> list[Any] | None:
    """Normalise a "list of things" kwarg, or None when it is not a real list.

    ``str``/``bytes``/``bytearray`` all register as ``collections.abc.Sequence``
    but are single scalar values here: iterating them yields characters (or
    ints), which made a forbidden-words check pass vacuously on ``b"word"``
    (audit 3.3). ``Mapping`` is rejected too — a dict is a set of key/value
    pairs, not a list of words.
    """
    if isinstance(value, (bytes, bytearray)):
        return [value.decode("utf-8", "replace")]
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return None
    if isinstance(value, Sequence):
        return list(value)
    return None


def _count_sentences(value: str) -> int:
    return len([sentence for sentence in re.split(r"[.!?]+", value) if sentence.strip()])


def _count_words(value: str) -> int:
    return len(value.split())


def _matches_relation(count: int, relation: object, target: object) -> bool:
    if not isinstance(target, (int, float)):
        return False
    rel = str(relation).strip().lower() if relation is not None else ""
    if rel in ("less than", "<"):
        return count < target
    if rel in ("at least", "greater than or equal to", ">="):
        return count >= target
    if rel in ("at most", "less than or equal to", "<="):
        return count <= target
    if rel in ("more than", "greater than", ">"):
        return count > target
    if rel in ("equal to", "exactly", "===", "=="):
        return count == target
    return False


def _blank_line_paragraphs(value: str) -> list[str]:
    """Paragraphs separated by blank lines — the official splitter used by the
    ``length_constraints:nth_paragraph_first_word`` instruction."""
    return [p for p in re.split(r"\n\s*\n", value) if p.strip()]


def verify_number_words(response: str, **kwargs: Any) -> bool:
    return _matches_relation(
        _count_words(response), kwargs.get("relation"), kwargs.get("num_words")
    )


def verify_number_sentences(response: str, **kwargs: Any) -> bool:
    return _matches_relation(
        _count_sentences(response), kwargs.get("relation"), kwargs.get("num_sentences")
    )


def verify_number_paragraphs(response: str, **kwargs: Any) -> bool:
    target = kwargs.get("num_paragraphs")
    if not isinstance(target, int):
        return False
    # Official IFEval separates paragraphs with the markdown divider "***" for
    # this instruction (NOT blank lines), so a response with only blank-line
    # breaks counts as a single paragraph. The reference evaluator trims empty
    # segments at the leading/trailing edges (e.g. "*** Para ***" is 1, not 3).
    parts = re.split(r"\s?\*\*\*\s?", response)
    while parts and not parts[0].strip():
        parts.pop(0)
    while parts and not parts[-1].strip():
        parts.pop()
    return len(parts) == target


def verify_nth_paragraph_first_word(response: str, **kwargs: Any) -> bool:
    nth = kwargs.get("nth_paragraph")
    first_word = kwargs.get("first_word")
    if not isinstance(nth, int) or not isinstance(first_word, str):
        return False
    # Official IFEval splits paragraphs on blank lines for this instruction.
    paragraphs = _blank_line_paragraphs(response)
    if nth < 1 or nth > len(paragraphs):
        return False
    words = paragraphs[nth - 1].split()
    return bool(words) and words[0].strip(string.punctuation).lower() == first_word.lower()


def verify_number_placeholders(response: str, **kwargs: Any) -> bool:
    required = kwargs.get("num_placeholders")
    return isinstance(required, int) and len(re.findall(r"\[.*?\]", response)) >= required


def verify_postscript(response: str, **kwargs: Any) -> bool:
    marker = kwargs.get("postscript_marker")
    if not isinstance(marker, str):
        return False
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = rf"\s*{re.escape(marker.lower())}.*$"
    return bool(re.findall(pattern, response.lower(), flags=re.MULTILINE))


def verify_number_bullet_lists(response: str, **kwargs: Any) -> bool:
    expected = kwargs.get("num_bullets")
    if not isinstance(expected, int):
        return False
    # Official IFEval counts only "* " and "- " bullets (no "+", no ordered
    # "1." lists). The first regex requires a non-"*" after "*" so "**bold**"
    # is not miscounted as a bullet.
    bullets = re.findall(r"^\s*\*[^\*].*$", response, flags=re.MULTILINE)
    bullets += re.findall(r"^\s*-.*$", response, flags=re.MULTILINE)
    return len(bullets) == expected


def verify_constrained_response(response: str, **kwargs: Any) -> bool:
    options = _as_item_list(
        kwargs.get("options", ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    )
    if options is None:
        return False
    return any(isinstance(option, str) and option in response.strip() for option in options)


def verify_number_highlighted_sections(response: str, **kwargs: Any) -> bool:
    expected = kwargs.get("num_highlights")
    if not isinstance(expected, int):
        return False
    # Find double-asterisk highlights first, then single-asterisk highlights that aren't part of doubles
    double_matches = re.findall(r"\*\*([^\n\*]+)\*\*", response)
    # Remove double-asterisk matches to avoid double-counting in single-asterisk regex
    clean_text = re.sub(r"\*\*[^\n\*]+\*\*", "", response)
    single_matches = re.findall(r"\*([^\n\*]+)\*", clean_text)
    total = len([m for m in double_matches if m.strip()]) + len([m for m in single_matches if m.strip()])
    return total >= expected


def verify_multiple_sections(response: str, **kwargs: Any) -> bool:
    splitter = kwargs.get("section_spliter") or kwargs.get("section_splitter")
    expected = kwargs.get("num_sections")
    if not isinstance(splitter, str) or not isinstance(expected, int):
        return False
    pattern = rf"\s?{re.escape(splitter)}\s?\d+\s?"
    return len(re.split(pattern, response)) - 1 >= expected


def verify_json_format(response: str, **kwargs: Any) -> bool:
    # Official semantics: the response must be raw JSON. Markdown fences are
    # NOT stripped — "```json ... ```" fails, matching the reference evaluator.
    try:
        json.loads(response.strip())
    except (json.JSONDecodeError, TypeError):
        return False
    return True


def verify_title(response: str, **kwargs: Any) -> bool:
    return bool(re.search(r"<<.+?>>", response))


def verify_keywords_existence(response: str, **kwargs: Any) -> bool:
    keywords = _as_item_list(kwargs.get("keywords"))
    if keywords is None:
        return False
    return all(
        isinstance(keyword, str) and re.search(re.escape(keyword), response, flags=re.IGNORECASE)
        for keyword in keywords
    )


def verify_keyword_frequency(response: str, **kwargs: Any) -> bool:
    keyword = kwargs.get("keyword")
    frequency = kwargs.get("frequency")
    if not isinstance(keyword, str) or not isinstance(frequency, int):
        return False
    return len(re.findall(re.escape(keyword), response, flags=re.IGNORECASE)) == frequency


def verify_forbidden_words(response: str, **kwargs: Any) -> bool:
    forbidden_words = _as_item_list(kwargs.get("forbidden_words"))
    if forbidden_words is None:
        return False
    for word in forbidden_words:
        if isinstance(word, str) and word.strip():
            w = word.strip()
            pattern = ""
            if w[0].isalnum() or w[0] == "_":
                pattern += r"\b"
            pattern += re.escape(w)
            if w[-1].isalnum() or w[-1] == "_":
                pattern += r"\b"
            if re.search(pattern, response, flags=re.IGNORECASE):
                return False
    return True


def verify_letter_frequency(response: str, **kwargs: Any) -> bool:
    letter = kwargs.get("letter")
    if not isinstance(letter, str) or len(letter) != 1:
        return False
    return _matches_relation(
        response.lower().count(letter.lower()),
        kwargs.get("let_relation"),
        kwargs.get("let_frequency"),
    )


def verify_response_language(response: str, **kwargs: Any) -> bool:
    language = kwargs.get("language")
    if not isinstance(language, str):
        return False
    expected = {"english": "en", "chinese": "zh-cn"}.get(language.lower(), language.lower())
    try:
        return detect(response) == expected
    except LangDetectException:
        # The reference evaluator treats indeterminate short text as compliant.
        return True


def verify_two_responses(response: str, **kwargs: Any) -> bool:
    # Official IFEval: split on the "******" divider, drop empty leading/trailing
    # segments, and require exactly two non-empty responses that differ.
    parts = response.split("******")
    while parts and not parts[0].strip():
        parts.pop(0)
    while parts and not parts[-1].strip():
        parts.pop()
    if len(parts) != 2:
        return False
    left, right = parts[0].strip(), parts[1].strip()
    return bool(left) and bool(right) and left != right


def verify_repeat_prompt(response: str, **kwargs: Any) -> bool:
    prompt = kwargs.get("prompt_to_repeat")
    return isinstance(prompt, str) and response.strip().lower().startswith(prompt.strip().lower())


def verify_end_checker(response: str, **kwargs: Any) -> bool:
    end_phrase = kwargs.get("end_phrase")
    return (
        isinstance(end_phrase, str)
        and response.strip().lower().endswith(end_phrase.strip().lower())
    )


def verify_quotation(response: str, **kwargs: Any) -> bool:
    # Official IFEval requires the whole response wrapped in double quotes
    # (single quotes don't count) and longer than one character.
    value = response.strip()
    return len(value) > 1 and value.startswith('"') and value.endswith('"')


def verify_capital_word_frequency(response: str, **kwargs: Any) -> bool:
    words = re.findall(r"\b[A-Z]+\b", response)
    return _matches_relation(
        len(words), kwargs.get("capital_relation"), kwargs.get("capital_frequency")
    )


def verify_english_lowercase(response: str, **kwargs: Any) -> bool:
    # Official semantics: a response with NO letters cannot demonstrate
    # lowercase compliance — it fails rather than vacuously passing.
    letters = re.findall(r"[a-zA-Z]", response)
    return bool(letters) and all(letter.islower() for letter in letters)


def verify_english_capital(response: str, **kwargs: Any) -> bool:
    letters = re.findall(r"[a-zA-Z]", response)
    return bool(letters) and all(letter.isupper() for letter in letters)


def verify_no_comma(response: str, **kwargs: Any) -> bool:
    return "," not in response


Verifier = Callable[..., bool]

VERIFIERS: dict[str, Verifier] = {
    "length_constraints:number_words": verify_number_words,
    "length_constraints:number_sentences": verify_number_sentences,
    "length_constraints:number_paragraphs": verify_number_paragraphs,
    "length_constraints:nth_paragraph_first_word": verify_nth_paragraph_first_word,
    "detectable_content:number_placeholders": verify_number_placeholders,
    "detectable_content:postscript": verify_postscript,
    "detectable_format:number_bullet_lists": verify_number_bullet_lists,
    "detectable_format:constrained_response": verify_constrained_response,
    "detectable_format:number_highlighted_sections": verify_number_highlighted_sections,
    "detectable_format:multiple_sections": verify_multiple_sections,
    "detectable_format:json_format": verify_json_format,
    "detectable_format:title": verify_title,
    "keywords:existence": verify_keywords_existence,
    "keywords:frequency": verify_keyword_frequency,
    "keywords:forbidden_words": verify_forbidden_words,
    "keywords:letter_frequency": verify_letter_frequency,
    "language:response_language": verify_response_language,
    "combination:two_responses": verify_two_responses,
    "combination:repeat_prompt": verify_repeat_prompt,
    "startend:end_checker": verify_end_checker,
    "startend:quotation": verify_quotation,
    "change_case:capital_word_frequency": verify_capital_word_frequency,
    "change_case:english_lowercase": verify_english_lowercase,
    "change_case:english_capital": verify_english_capital,
    "punctuation:no_comma": verify_no_comma,
}


def verify_instruction(instruction_id: str, response: str, kwargs: Mapping[str, Any]) -> bool:
    """Check one IFEval instruction and fail closed on malformed data."""
    verifier = VERIFIERS.get(instruction_id)
    if verifier is None:
        return False
    try:
        return verifier(response, **kwargs)
    except (TypeError, ValueError, re.error):
        return False


def verify_all(
    instruction_ids: Sequence[str], response: str, kwargs_list: Sequence[Mapping[str, Any]]
) -> bool:
    """Return true only when every instruction in a prompt is satisfied."""
    # Same str-as-Sequence trap as above: a bare instruction id or a bare kwargs
    # mapping is a single element, not a list to zip character-by-character.
    if isinstance(instruction_ids, (str, bytes, bytearray)) or isinstance(
        kwargs_list, (str, bytes, bytearray)
    ):
        return False
    if not isinstance(instruction_ids, Sequence) or not isinstance(kwargs_list, Sequence):
        return False
    if len(instruction_ids) != len(kwargs_list):
        return False
    return all(
        verify_instruction(instruction_id, response, kwargs)
        for instruction_id, kwargs in zip(instruction_ids, kwargs_list, strict=True)
    )
