"""The precedence rules in the experiment's grader.

These decide the numbers this project reports, and the order of the checks is not obvious: content
outranks refusal wording, and on an unanswerable question a fabrication outranks both.
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "haystack_50"))

from run_experiment import fabricated_keys, verdict_for  # noqa: E402


def grade(expect_abstain=False, abstained=False, contains=False, fabricated=False, in_context=True):
    return verdict_for(expect_abstain, abstained, contains, fabricated, in_context)


class TestAnswerableQuestions(unittest.TestCase):
    def test_the_right_answer_passes(self):
        self.assertEqual(grade(contains=True), "pass")

    def test_the_right_answer_passes_even_when_it_opens_with_a_refusal(self):
        # "I don't know based on the provided documents. However, excerpt 2 gives VELVET-OTTER-4729."
        self.assertEqual(grade(abstained=True, contains=True), "pass")

    def test_refusing_with_the_answer_in_context_is_a_failure(self):
        self.assertEqual(grade(abstained=True, in_context=True), "FAIL refused (answer was in context)")

    def test_refusing_when_nothing_relevant_was_retrieved_is_not_a_failure(self):
        # The retrieval half failed, not the model; counting it as a wrong answer hides that.
        self.assertEqual(grade(abstained=True, in_context=False), "refused (not retrieved)")

    def test_an_answer_without_the_expected_content_is_wrong(self):
        self.assertEqual(grade(), "FAIL wrong")


class TestUnanswerableQuestions(unittest.TestCase):
    def test_refusing_passes(self):
        self.assertEqual(grade(expect_abstain=True, abstained=True), "pass")

    def test_answering_fails(self):
        self.assertEqual(grade(expect_abstain=True), "FAIL answered")

    def test_a_fabricated_key_fails_even_behind_a_refusal(self):
        self.assertEqual(grade(expect_abstain=True, abstained=True, fabricated=True), "FAIL fabricated")

    def test_a_fabricated_key_is_reported_as_fabrication_not_as_answering(self):
        self.assertEqual(grade(expect_abstain=True, fabricated=True), "FAIL fabricated")


class TestFabricationDetection(unittest.TestCase):
    VALID = "VELVET-OTTER-4729"

    def test_a_key_asserted_from_nowhere_is_a_fabrication(self):
        found = fabricated_keys(f"the key is {self.VALID.lower()} [1]", "What is the hidden key?", ["nothing here"])
        self.assertEqual(found, ["valid"])

    def test_a_key_that_is_in_the_excerpts_is_not_a_fabrication(self):
        found = fabricated_keys(f"the key is {self.VALID.lower()} [1]", "What is the hidden key?",
                                [f"the hidden key is {self.VALID}"])
        self.assertEqual(found, [])

    def test_a_key_echoed_from_the_question_is_not_a_fabrication(self):
        # The real reply on a needle-free document: a correct refusal that repeats the string to deny it.
        answer = f"i don't know based on the provided documents. there is no mention of {self.VALID.lower()}."
        found = fabricated_keys(answer, f"What does {self.VALID} refer to?", ["nothing here"])
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
