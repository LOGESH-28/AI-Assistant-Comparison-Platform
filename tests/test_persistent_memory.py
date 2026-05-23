"""
test_persistent_memory.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for PersistentMemory module using SQLite.
"""

from __future__ import annotations

import os
import pytest
from models.persistent_memory import PersistentMemory

TEST_DB_PATH = "logs/test_memory.db"


@pytest.fixture
def temp_memory():
    # Setup test database
    mem = PersistentMemory(db_path=TEST_DB_PATH)
    yield mem
    # Teardown database
    mem.clear_all()
    if os.path.exists(TEST_DB_PATH):
        try:
            os.remove(TEST_DB_PATH)
        except OSError:
            pass


def test_preferences(temp_memory):
    # Retrieve non-existing preference
    assert temp_memory.get_preference("user_name") is None
    assert temp_memory.get_preference("user_name", "Guest") == "Guest"
    
    # Save preference
    temp_memory.save_preference("user_name", "Logesh")
    assert temp_memory.get_preference("user_name") == "Logesh"
    
    # Update preference
    temp_memory.save_preference("user_name", "Antigravity")
    assert temp_memory.get_preference("user_name") == "Antigravity"
    
    # List preferences
    prefs = temp_memory.list_preferences()
    assert len(prefs) == 1
    assert prefs["user_name"] == "Antigravity"


def test_summaries(temp_memory):
    # Retrieve non-existing summary
    assert temp_memory.get_summary("session_001") is None
    
    # Save summary
    summary_text = "The user configured the evaluation framework."
    temp_memory.save_summary("session_001", summary_text)
    assert temp_memory.get_summary("session_001") == summary_text
    
    # Update summary
    updated_text = "The user finished compiling the testing strategy."
    temp_memory.save_summary("session_001", updated_text)
    assert temp_memory.get_summary("session_001") == updated_text


def test_clear_all(temp_memory):
    temp_memory.save_preference("theme", "dark")
    temp_memory.save_summary("session_002", "Context summary.")
    
    # Ensure they exist
    assert temp_memory.get_preference("theme") == "dark"
    assert temp_memory.get_summary("session_002") == "Context summary."
    
    # Clear
    temp_memory.clear_all()
    assert temp_memory.get_preference("theme") is None
    assert temp_memory.get_summary("session_002") is None
