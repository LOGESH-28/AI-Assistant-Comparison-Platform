"""
test_tool_routing.py
~~~~~~~~~~~~~~~~~~~~
Unit tests for the ToolRouter execution routes and AST calculator safety.
"""

from __future__ import annotations

import pytest
from models.tool_routing import ToolRouter, safe_calculate


def test_safe_calculator():
    # Basic math
    assert safe_calculate("2 + 2") == "4"
    assert safe_calculate("15 * 6") == "90"
    assert float(safe_calculate("10 / 4")) == 2.5
    assert safe_calculate("2 ** 3") == "8"
    assert safe_calculate("-5 + 10") == "5"
    assert safe_calculate("(2 + 3) * 4") == "20"
    
    # Invalid character stripping & evaluation
    # characters that are not digits or math symbols get stripped
    assert safe_calculate("2 + 3") == "5"

    # Malicious injection attempt (calls builtins or letters)
    # Since letters are stripped, it ends up parsing only the numeric and operator characters
    res_unsafe = safe_calculate("__import__('os').system('dir')")
    assert "Error" in res_unsafe or res_unsafe.strip() == ""


def test_tool_router_datetime():
    router = ToolRouter()
    
    # Datetime triggers
    reply, executed = router.route_and_execute("Tell me the current time.")
    assert executed
    assert "[Datetime Result]" in reply
    
    reply, executed = router.route_and_execute("what is today's date?")
    assert executed
    assert "[Datetime Result]" in reply


def test_tool_router_calculator():
    router = ToolRouter()
    
    # Calculation triggers
    reply, executed = router.route_and_execute("Calculate 120 * 45")
    assert executed
    assert "[Calculator Result]" in reply
    assert "5400" in reply


def test_tool_router_web_retrieval():
    router = ToolRouter()
    
    # Search triggers
    reply, executed = router.route_and_execute("Search for info on Groq")
    assert executed
    assert "[Web Result]" in reply
    assert "LPU" in reply


def test_tool_router_qa():
    router = ToolRouter()
    
    # Contextual QA matching
    context = "DeepMind is an AI research laboratory owned by Google. It was founded in London in 2010."
    
    reply, executed = router.route_and_execute("Who founded DeepMind?", qa_context=context)
    assert executed
    assert "[QA Result]" in reply
    assert "founded in London in 2010" in reply
    
    # No matches trigger
    reply, executed = router.route_and_execute("What is the capital of Japan?", qa_context=context)
    assert executed
    assert "No direct matches found" in reply
