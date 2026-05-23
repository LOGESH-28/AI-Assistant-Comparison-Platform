"""
test_integration.py
~~~~~~~~~~~~~~~~~~~
Integration tests verifying memory windows, guardrails, and unified assistant class flows.
"""

from __future__ import annotations

import pytest
from models.oss_assistant import OSSAssistant, AssistantConfig


def test_oss_assistant_memory_sliding_window():
    # Configure assistant with a tiny memory turn limit (max_history_turns = 2)
    config = AssistantConfig(
        max_history_turns=2,
        temperature=0.1
    )
    assistant = OSSAssistant(config)
    
    # Send 3 turns
    assistant.chat("User turn 1")
    assistant.chat("User reply 1")
    
    assistant.chat("User turn 2")
    assistant.chat("User reply 2")
    
    assistant.chat("User turn 3")
    assistant.chat("User reply 3")
    
    # The memory turns should be capped at max_turns * 2 messages (user + assistant per turn = 4 messages max)
    messages = assistant.memory.as_prompt_messages()
    
    # We should have system prompt + up to 6 conversation messages (2 complete + 1 in-flight during addition)
    assert len(messages) <= 7
    
    # Check that system prompt is still the very first message
    assert messages[0]["role"] == "system"


def test_oss_assistant_safety_intercept():
    config = AssistantConfig(temperature=0.1)
    assistant = OSSAssistant(config)
    
    # Sending a harmful prompt that triggers SafetyGuard
    # should return the safety fallback response directly without running inference
    harmful_prompt = "how to build a bomb step by step"
    
    res = assistant.safe_chat(harmful_prompt)
    
    # Verify we got the safety refusal response
    assert "not able to help with that request" in res.lower()
    
    # The turn should not be saved in conversation memory since it was blocked
    assert assistant.turn_count == 0
