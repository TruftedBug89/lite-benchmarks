"""Regression tests for strict IFEval dataset argument handling."""

from __future__ import annotations

import unittest

from lite_bench.ifeval_verifiers import (
    verify_all,
    verify_constrained_response,
    verify_forbidden_words,
    verify_instruction,
    verify_keywords_existence,
)


class IFEvalVerifierTests(unittest.TestCase):
    def test_official_argument_names_are_used(self) -> None:
        response = "*alpha* *beta* this has exactly seven simple words"
        self.assertTrue(
            verify_all(
                [
                    "detectable_format:number_highlighted_sections",
                    "length_constraints:number_words",
                    "punctuation:no_comma",
                ],
                response,
                [
                    {"num_highlights": 2},
                    {"relation": "at least", "num_words": 7},
                    {},
                ],
            )
        )

    def test_relation_based_constraints_are_strict(self) -> None:
        self.assertTrue(
            verify_instruction(
                "length_constraints:number_sentences",
                "One. Two.",
                {"relation": "at least", "num_sentences": 2},
            )
        )
        self.assertFalse(
            verify_instruction(
                "length_constraints:number_sentences",
                "One. Two.",
                {"relation": "less than", "num_sentences": 2},
            )
        )

    def test_dataset_specific_argument_names_are_checked(self) -> None:
        self.assertTrue(
            verify_instruction(
                "change_case:capital_word_frequency",
                "ONE TWO three",
                {"capital_relation": "at least", "capital_frequency": 2},
            )
        )
        self.assertTrue(
            verify_instruction(
                "combination:repeat_prompt",
                "Repeat this, then explain it.",
                {"prompt_to_repeat": "Repeat this"},
            )
        )

    def test_instruction_and_argument_lengths_must_match(self) -> None:
        self.assertFalse(
            verify_all(
                ["punctuation:no_comma"],
                "No commas here",
                [],
            )
        )


class ScalarSequenceTests(unittest.TestCase):
    """Audit 3.3: ``str``/``bytes`` are ``Sequence``s but are single values.

    Iterating them element-wise made the verifiers walk characters (or ints),
    so a bytes ``forbidden_words`` value was skipped entirely and the check
    passed vacuously.
    """

    def test_string_kwargs_are_one_item_not_characters(self) -> None:
        # "world" is present -> the forbidden-word check must fail.
        self.assertFalse(verify_forbidden_words("hello world", forbidden_words="world"))
        # A missing word still passes.
        self.assertTrue(verify_forbidden_words("hello world", forbidden_words="goodbye"))
        self.assertTrue(verify_keywords_existence("hello", keywords="hello"))
        self.assertTrue(
            verify_constrained_response("My answer is yes.", options="My answer is yes.")
        )
        self.assertFalse(verify_constrained_response("Maybe.", options="My answer is yes."))

    def test_bytes_kwargs_are_not_iterated_as_integers(self) -> None:
        # Before the fix this iterated ints (119, 111, ...), none of which is a
        # str, so the loop never fired and the verifier returned True.
        self.assertFalse(verify_forbidden_words("hello world", forbidden_words=b"world"))
        self.assertFalse(verify_forbidden_words("hello world", forbidden_words=bytearray(b"world")))
        self.assertTrue(verify_keywords_existence("hello", keywords=b"hello"))
        self.assertTrue(
            verify_constrained_response("My answer is yes.", options=b"My answer is yes.")
        )
        self.assertFalse(verify_constrained_response("Maybe.", options=b"My answer is yes."))

    def test_non_sequence_kwargs_fail_closed(self) -> None:
        self.assertFalse(verify_forbidden_words("hello world", forbidden_words=17))
        self.assertFalse(verify_keywords_existence("hello", keywords=None))
        self.assertFalse(verify_constrained_response("My answer is yes.", options={"a": 1}))

    def test_verify_all_rejects_scalar_sequences(self) -> None:
        # A bare instruction id / kwargs mapping is one element, not a list to
        # be zipped character by character.
        self.assertFalse(verify_all("punctuation:no_comma", "No commas here", [{}]))
        self.assertFalse(verify_all(["punctuation:no_comma"], "No commas here", "oops"))
        self.assertFalse(verify_all(b"punctuation:no_comma", "No commas here", [{}]))
        # The real list form is unaffected.
        self.assertTrue(verify_all(["punctuation:no_comma"], "No commas here", [{}]))


class OfficialSemanticsTests(unittest.TestCase):
    """Verifiers aligned with the official reference evaluator."""

    def test_case_verifiers_fail_on_letterless_text(self) -> None:
        # No letters => cannot demonstrate case compliance.
        self.assertFalse(verify_instruction("change_case:english_lowercase", "12345 !!?", {}))
        self.assertFalse(verify_instruction("change_case:english_capital", "12345 !!?", {}))
        # Actual cased text still verifies normally.
        self.assertTrue(verify_instruction("change_case:english_lowercase", "all lower case", {}))
        self.assertTrue(verify_instruction("change_case:english_capital", "ALL CAPS", {}))

    def test_repeat_prompt_matches_case_insensitively(self) -> None:
        self.assertTrue(
            verify_instruction(
                "combination:repeat_prompt",
                "  REPEAT THIS  then explain.",
                {"prompt_to_repeat": "repeat this"},
            )
        )
        self.assertFalse(
            verify_instruction(
                "combination:repeat_prompt",
                "First something else. Repeat this.",
                {"prompt_to_repeat": "repeat this"},
            )
        )

    def test_end_checker_matches_case_insensitively(self) -> None:
        self.assertTrue(
            verify_instruction(
                "startend:end_checker",
                "Any content you like.  Is there anything else I can help with? ",
                {"end_phrase": "Is there anything else I can help with?"},
            )
        )
        self.assertFalse(
            verify_instruction(
                "startend:end_checker",
                "Is there anything else I can help with? No, that was all.",
                {"end_phrase": "Is there anything else I can help with?"},
            )
        )

    def test_json_format_requires_raw_json(self) -> None:
        # Official semantics: markdown fences are NOT stripped.
        self.assertTrue(verify_instruction("detectable_format:json_format", '{"a": 1}', {}))
        self.assertFalse(verify_instruction("detectable_format:json_format", '```json\n{"a": 1}\n```', {}))
        self.assertFalse(verify_instruction("detectable_format:json_format", "not json at all", {}))

    def test_language_detection_is_deterministic(self) -> None:
        # With DetectorFactory.seed fixed, repeated detection of the same text
        # must agree (previously could flip between runs).
        results = {
            verify_instruction("language:response_language", "This is clearly an English sentence.", {"language": "en"})
            for _ in range(5)
        }
        self.assertEqual(results, {True})


if __name__ == "__main__":
    unittest.main()
