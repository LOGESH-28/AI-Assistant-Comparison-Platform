"""
test_api_failures.py
~~~~~~~~~~~~~~~~~~~~
Resiliency tests simulating Groq API errors (401, 429, 503) and validation.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from groq import APIStatusError, APIError
from models.groq_assistant import GroqAssistant, GroqConfig


@pytest.fixture
def mock_groq_client():
    with patch("models.groq_assistant.Groq") as mock_class:
        mock_client = MagicMock()
        mock_class.return_value = mock_client
        yield mock_client


def test_groq_api_401_unauthorized(mock_groq_client):
    # Simulate a 401 Unauthorized API error from Groq client
    mock_request = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.json.return_value = {"error": {"message": "Invalid API Key"}}
    
    # Configure the completions.create mock to raise APIStatusError
    mock_groq_client.chat.completions.create.side_effect = APIStatusError(
        message="Error code: 401 - Invalid API Key",
        response=mock_response,
        body=mock_response.json()
    )

    # Initialize assistant (will use the mocked client)
    config = GroqConfig()
    assistant = GroqAssistant(config, api_key="mock_invalid_key")
    
    # Execute chat and check fallback recovery
    response = assistant.chat("Tell me a joke.")
    
    # Verify it doesn't crash, but outputs a clean error fallback
    assert "[Error:" in response or "error" in response.lower()
    # Check that memory turn is rolled back and history remains empty
    assert assistant.turn_count == 0


def test_groq_api_429_rate_limit(mock_groq_client):
    # Simulate a 429 Rate Limit API error
    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_response.json.return_value = {"error": {"message": "Rate limit exceeded"}}
    
    mock_groq_client.chat.completions.create.side_effect = APIStatusError(
        message="Error code: 429 - Rate Limit Exceeded",
        response=mock_response,
        body=mock_response.json()
    )

    config = GroqConfig()
    assistant = GroqAssistant(config, api_key="mock_key")
    
    response = assistant.chat("Hello there.")
    assert "[API error" in response
    assert assistant.turn_count == 0


def test_groq_api_503_service_unavailable(mock_groq_client):
    # Simulate a 503 Service Unavailable error
    mock_response = MagicMock()
    mock_response.status_code = 503
    mock_response.json.return_value = {"error": {"message": "Service Unavailable"}}
    
    mock_groq_client.chat.completions.create.side_effect = APIStatusError(
        message="Error code: 503 - Service Unavailable",
        response=mock_response,
        body=mock_response.json()
    )

    config = GroqConfig()
    assistant = GroqAssistant(config, api_key="mock_key")
    
    response = assistant.chat("Test query.")
    assert "[API error" in response
    assert assistant.turn_count == 0
