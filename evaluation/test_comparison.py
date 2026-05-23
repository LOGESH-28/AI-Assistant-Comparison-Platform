"""
DeepEval test suite for comparing Groq vs HuggingFace responses.
Run with: deepeval test run evaluation/test_comparison.py
"""

import os
import pytest
from dotenv import load_dotenv
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric

load_dotenv()

# ── Sample test cases ─────────────────────────────────────────────────────────
TEST_INPUTS = [
    {
        "input": "What is the capital of France?",
        "expected_output": "Paris",
    },
    {
        "input": "Explain what machine learning is in one sentence.",
        "expected_output": "Machine learning is a subset of AI where systems learn from data.",
    },
]


def get_groq_response(prompt: str) -> str:
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
    )
    return resp.choices[0].message.content


@pytest.mark.parametrize("test_data", TEST_INPUTS)
def test_groq_answer_relevancy(test_data):
    actual_output = get_groq_response(test_data["input"])

    test_case = LLMTestCase(
        input=test_data["input"],
        actual_output=actual_output,
        expected_output=test_data["expected_output"],
    )

    metric = AnswerRelevancyMetric(threshold=0.7)
    assert_test(test_case, [metric])
