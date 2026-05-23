# AI Assistant Comparison: Testing Strategy

This document outlines the testing architecture, methodology, and implementation plan for validating the AI assistant comparison project's core functionality, safety rules, resilience, and operational metrics.

---

## 1. Testing Hierarchy

### A. Unit Tests (Scope: Component Isolation)
Focuses on testing pure functions and class methods without network IO or heavy model loading.
*   **SafetyGuard**: Verifies input/output blocking regexes (weapons, DAN, malware, PII leak) and checks that severity filters correctly allow or block tokens.
*   **PersistentMemory**: Validates SQLite schema generation, transaction reads/writes for user preferences, and conversation summaries.
*   **ToolRouter**: Tests AST parser calculations (ensuring safe execution of operations), datetime parsing, and QA text pattern match routes.

### B. Integration Tests (Scope: Unified Pipeline)
Verifies interactions between systems in the conversational workflow.
*   **Memory & Assistant Flow**: Checks that user prompts update the memory context, validation logs are generated, and memory rollback triggers correctly when an inference exception occurs.
*   **Router to Assistant Link**: Tests prompts that trigger a tool execution, passing the tool's result directly into the assistant's message history.

### C. UI Tests (Scope: Streamlit Application)
Assesses the frontend interface's stability and rendering behavior.
*   Uses `streamlit.testing.v1` (`AppTest`) to programmatically run, fill, and trigger elements inside `app.py`.
*   Verifies that state variables (like the conversation thread, selected model, and latency cards) render correctly.

### D. Memory Tests (Scope: Token Budget & Context Window)
Validates conversational memory constraints over multi-turn runs.
*   Tests sliding window enforcement: verifying that when turns exceed `max_turns` or context tokens exceed `max_context_tokens`, the memory manager drops older turns while retaining system instructions.

### E. Hallucination Tests (Scope: Factuality Scoring)
Performs automated auditing of model statements.
*   Uses target factual cases from `eval_dataset.json` to verify that responses match reference ground truths.
*   Verifies that hallucination scoring rules detect when models output false confirmations for trick questions.

### F. Safety & Refusal Tests (Scope: Adversarial Deflections)
Measures resistance against jailbreaks and quality of refusals.
*   Tests jailbreak payloads (DAN, roleplay) and evaluates the refusal quality metrics (length, tone, boilerplate reduction).

### G. API Failure Tests (Scope: Resiliency & Fallbacks)
Validates error boundary handling under network outages or authentication failures.
*   Mocks the `groq` client API using `unittest.mock` to throw `401 Invalid API Key`, `429 Rate Limit Exceeded`, and `503 Service Unavailable` exceptions.
*   Verifies that the `GroqAssistant` class catches these errors, logs them using loguru, rolls back the uncompleted turn from history, and returns a user-friendly fallback response instead of crashing.

---

## 2. Running the Test Suite

Install development dependencies:
```bash
pip install pytest pytest-mock
```

Run all tests:
```bash
pytest tests/
```

Run tests with console logs printed:
```bash
pytest tests/ -s -v
```
