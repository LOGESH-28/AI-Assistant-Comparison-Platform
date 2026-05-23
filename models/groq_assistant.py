"""
groq_assistant.py
~~~~~~~~~~~~~~~~~
Production-ready hosted AI assistant powered by the Groq API (Llama 3).

Design mirrors OSSAssistant so both can be swapped transparently:
  - Same public API : chat(), stream(), reset(), history, turn_count
  - Same memory     : ConversationMemory (sliding window + token budget)
  - Same config     : GroqConfig dataclass, live-updatable between calls

Key differences vs OSSAssistant
---------------------------------
  - No local model — all inference happens on Groq's cloud.
  - No torch / transformers dependency in this file.
  - Token budget is enforced via character-estimate (no local tokenizer);
    Groq enforces its own context limits and returns a clear API error if
    the prompt is too long — we catch and surface that gracefully.
  - Adds stream() method that yields text chunks for Streamlit st.write_stream().
  - Adds per-call latency tracking (first-token + total).

Supported Llama 3 models on Groq (as of 2025)
----------------------------------------------
  llama3-8b-8192          — fast,  8 B params, 8 192 token context
  llama3-70b-8192         — smart, 70 B params, 8 192 token context
  llama-3.1-8b-instant    — fastest, 128 K context
  llama-3.3-70b-versatile — best quality, 128 K context  ← default

Usage (standalone)
------------------
    from models.groq_assistant import GroqAssistant
    bot = GroqAssistant()
    print(bot.chat("Explain transformers in one sentence."))

Usage (Streamlit — blocking)
----------------------------
    if "groq_bot" not in st.session_state:
        st.session_state.groq_bot = GroqAssistant()
    reply = st.session_state.groq_bot.chat(user_input)
    st.write(reply)

Usage (Streamlit — streaming)
------------------------------
    if "groq_bot" not in st.session_state:
        st.session_state.groq_bot = GroqAssistant()
    with st.chat_message("assistant"):
        reply = st.write_stream(st.session_state.groq_bot.stream(user_input))
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, Generator, Iterator, List, Optional

from groq import Groq, APIError, APIConnectionError, RateLimitError, APIStatusError
from dotenv import load_dotenv

from models.base_assistant import BaseAssistant
from models.memory_manager import ConversationMemory
from models.logger_config import logger

load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────
# Latency snapshot
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LatencyStats:
    """
    Timing data captured after each call to chat() or stream().

    Attributes
    ----------
    first_token_ms : float
        Milliseconds from API call start until the first token was received.
        For blocking chat() this equals total_ms (no streaming).
    total_ms : float
        Total wall-clock time from API call start until full response received.
    prompt_tokens : int
        Tokens in the prompt as reported by the Groq usage object (0 if unknown).
    completion_tokens : int
        Tokens generated as reported by Groq (0 if unknown).
    """
    first_token_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def tokens_per_second(self) -> float:
        """Approximate generation throughput (completion tokens / total seconds)."""
        if self.total_ms <= 0 or self.completion_tokens <= 0:
            return 0.0
        return self.completion_tokens / (self.total_ms / 1_000)

    def __str__(self) -> str:
        return (
            f"first_token={self.first_token_ms:.0f}ms | "
            f"total={self.total_ms:.0f}ms | "
            f"prompt_tokens={self.prompt_tokens} | "
            f"completion_tokens={self.completion_tokens} | "
            f"tok/s={self.tokens_per_second:.1f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Configuration dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GroqConfig:
    """
    All tunable parameters for the Groq assistant.
    Changing any field on an already-instantiated GroqAssistant takes effect
    on the very next call to chat() or stream() — no restart required.
    """

    # Model identity
    model_id: str = "llama-3.3-70b-versatile"

    # Generation knobs — passed directly to the Groq API
    max_tokens: int = 1_024        # max tokens the model may generate per turn
    temperature: float = 0.7       # 0 → deterministic, 1 → very creative
    top_p: float = 0.9             # nucleus sampling; 1 = disabled
    stream: bool = True            # whether chat() uses streaming internally

    # Memory / context management
    max_history_turns: int = 10    # sliding window: retain last N pairs
    # Groq context limits vary by model; 6 000 chars ≈ ~1 500 tokens (rough)
    # enforce_token_budget() uses char-estimate; Groq enforces exact limits.
    max_context_chars: int = 24_000  # character budget for history trim

    system_prompt: str = (
        "You are a helpful, harmless, and honest AI assistant. "
        "Answer concisely and accurately."
    )

    # Retry / timeout
    max_retries: int = 2           # retry transient errors this many times
    timeout_seconds: float = 60.0  # per-request timeout


# ─────────────────────────────────────────────────────────────────────────────
# Main assistant class
# ─────────────────────────────────────────────────────────────────────────────

class GroqAssistant(BaseAssistant):
    """
    Multi-turn conversational assistant backed by the Groq cloud API.
    Implements the BaseAssistant interface — interchangeable with OSSAssistant.

    Public API (from BaseAssistant)
    --------------------------------
    chat(msg)    → str           Blocking; assembles full reply from stream.
    stream(msg)  → Iterator[str] Streaming; yields chunks via Groq SDK.
    reset()                       Clear conversation history.
    history      → list          Read-only message list.
    turn_count   → int           Complete turns in this session.
    memory       → ConversationMemory
    get_info()   → dict          Structured state snapshot.
    chat_batch() → list[dict]    Evaluation-ready batch runner.

    Extra (Groq-specific)
    ----------------------
    last_latency → LatencyStats  Timing data from most-recent call.
    backend_name → str           Active model ID.

    Thread safety
    -------------
    Each instance holds its own Groq client and ConversationMemory.
    Multiple instances (e.g. different Streamlit sessions) are fully isolated.
    """

    def __init__(
        self,
        config: Optional[GroqConfig] = None,
        api_key: Optional[str] = None,
    ) -> None:
        """
        Parameters
        ----------
        config  : GroqConfig, optional — defaults to GroqConfig().
        api_key : str, optional — falls back to GROQ_API_KEY env variable.
        """
        self.config = config or GroqConfig()

        # Resolve API key: explicit argument > environment variable
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. "
                "Add it to your .env file or pass api_key= to GroqAssistant()."
            )

        # Instantiate the Groq client (connection pooled internally by SDK)
        self._client = Groq(
            api_key=resolved_key,
            timeout=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
        )

        # ConversationMemory: handles turn window + char-budget trimming
        # Note: we pass max_context_tokens=0 to disable the tokenizer-based
        # budget; instead we use _trim_by_chars() which works without a tokenizer.
        self._memory = ConversationMemory(
            max_turns=self.config.max_history_turns,
            max_context_tokens=999_999,   # effectively disabled; see _trim_by_chars
            system_prompt=self.config.system_prompt,
        )

        # Latency stats from the most recent call (None before first call)
        self.last_latency: Optional[LatencyStats] = None

        logger.info(
            f"GroqAssistant ready | model={self.config.model_id} | "
            f"max_history_turns={self.config.max_history_turns}"
        )

    # ── Abstract interface implementation ─────────────────────────────────────

    @property
    def backend_name(self) -> str:
        """Active model ID — used in get_info() and UI labels."""
        return self.config.model_id

    def chat(self, user_message: str) -> str:
        """
        Send a message and return the complete reply as a string.

        Internally uses streaming so latency.first_token_ms is still tracked.
        The full response is assembled before returning — callers see a single
        string exactly like OSSAssistant.chat().

        Args:
            user_message: The user's input text.

        Returns:
            The assistant's reply as a plain string.
        """
        reply_chunks: List[str] = []
        for chunk in self._call_api(user_message, streaming=True):
            reply_chunks.append(chunk)
        return "".join(reply_chunks)

    def stream(self, user_message: str) -> Iterator[str]:
        """
        Send a message and yield reply text chunk-by-chunk.

        Designed for Streamlit's st.write_stream():
            reply = st.write_stream(bot.stream(user_input))

        Each yielded string is a partial token or a small group of tokens
        as delivered by the Groq streaming API.

        Memory is updated atomically: the full reply is saved to history
        only after the generator is exhausted (or raises). If the caller
        abandons the generator mid-stream, history is NOT updated — the
        caller should handle that edge case if needed.

        Args:
            user_message: The user's input text.

        Yields:
            str: Incremental text chunks of the assistant's reply.
        """
        yield from self._call_api(user_message, streaming=True)

    # ── Core API call ─────────────────────────────────────────────────────────

    def _call_api(
        self, user_message: str, *, streaming: bool
    ) -> Generator[str, None, None]:
        """
        Shared implementation for both chat() and stream().

        Flow
        ----
        1. Validate input.
        2. Sync live config into memory.
        3. Register user message in memory (opens a Turn).
        4. Trim history by character budget.
        5. Call Groq API (streaming always enabled for latency tracking).
        6. Yield chunks; accumulate full reply.
        7. Save reply to memory (closes the Turn) and log latency.
        8. On any error: rollback the open Turn, log, re-raise.

        Yields
        ------
        str: Text chunks from the streaming API response.
        """
        # ── 1. Validate ───────────────────────────────────────────────────────
        user_message = (user_message or "").strip()
        if not user_message:
            yield "Please enter a message."
            return

        # ── 2. Sync live config ───────────────────────────────────────────────
        self._sync_memory_config()

        # ── 3. Register user message ──────────────────────────────────────────
        self._memory.add_user_message(user_message)

        # ── 4. Character-budget trim ──────────────────────────────────────────
        # Groq has its own token limits; we trim history by estimated char count
        # so we never send a payload we know is too large.
        self._trim_by_chars()

        # ── 5. Build messages for the API ─────────────────────────────────────
        messages = self._memory.as_prompt_messages()

        # ── 6. Call Groq API with timing ──────────────────────────────────────
        stats = LatencyStats()
        call_start = time.perf_counter()
        full_reply_parts: List[str] = []

        try:
            response = self._client.chat.completions.create(
                model=self.config.model_id,
                messages=messages,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                stream=True,   # always stream internally for first-token tracking
            )

            first_token_recorded = False

            for chunk in response:
                delta_content = chunk.choices[0].delta.content
                if delta_content is None:
                    continue

                # Record first-token latency on the very first non-empty chunk
                if not first_token_recorded:
                    stats.first_token_ms = (time.perf_counter() - call_start) * 1_000
                    first_token_recorded = True

                full_reply_parts.append(delta_content)
                yield delta_content   # stream to caller

            # Capture usage if the final chunk includes it
            try:
                if hasattr(chunk, "usage") and chunk.usage:
                    stats.prompt_tokens = chunk.usage.prompt_tokens or 0
                    stats.completion_tokens = chunk.usage.completion_tokens or 0
            except Exception:
                pass  # usage data is optional; never fail because of it

        except RateLimitError as exc:
            self._memory.rollback_last_user_message()
            logger.error(f"Groq rate limit hit: {exc}")
            yield "[Rate limit reached — please wait a moment and try again.]"
            return

        except APIConnectionError as exc:
            self._memory.rollback_last_user_message()
            logger.error(f"Groq connection error: {exc}")
            yield "[Connection error — check your network and try again.]"
            return

        except APIStatusError as exc:
            self._memory.rollback_last_user_message()
            logger.error(f"Groq API status error {exc.status_code}: {exc.message}")
            yield f"[API error {exc.status_code}: {exc.message}]"
            return

        except APIError as exc:
            self._memory.rollback_last_user_message()
            logger.error(f"Groq API error: {exc}")
            yield f"[Groq API error: {exc}]"
            return

        except Exception as exc:
            self._memory.rollback_last_user_message()
            logger.error(f"Unexpected error during Groq call: {exc}")
            yield f"[Unexpected error: {exc}]"
            return

        # ── 7. Save reply and record total latency ────────────────────────────
        full_reply = "".join(full_reply_parts).strip()

        if full_reply:
            self._memory.add_assistant_reply(full_reply)
        else:
            # Empty reply — treat as a failed turn so history stays consistent
            self._memory.rollback_last_user_message()
            logger.warning("Groq returned an empty reply; turn not saved to memory.")

        stats.total_ms = (time.perf_counter() - call_start) * 1_000
        self.last_latency = stats
        logger.info(
            f"Groq turn complete | {stats} | "
            f"model={self.config.model_id}"
        )

    # ── Character-budget trimming ─────────────────────────────────────────────

    def _trim_by_chars(self) -> None:
        """
        Evict oldest complete turns until the total character count of all
        messages (system prompt + history) fits within max_context_chars.

        Using character count instead of tokens avoids a dependency on a
        local tokenizer. It's a conservative estimate: real token count is
        always ≤ character count for English text.
        """
        while True:
            total_chars = sum(
                len(m["content"])
                for m in self._memory.as_prompt_messages()
            )
            if total_chars <= self.config.max_context_chars:
                break

            # Try to evict the oldest complete turn
            evict_idx = next(
                (i for i, t in enumerate(self._memory._turns) if t.is_complete),
                None,
            )
            if evict_idx is None:
                logger.warning(
                    f"Character budget exceeded ({total_chars} > "
                    f"{self.config.max_context_chars}) but no complete turns to evict."
                )
                break

            evicted = self._memory._turns.pop(evict_idx)
            logger.debug(
                f"Char budget: evicted turn | chars={total_chars} > "
                f"{self.config.max_context_chars} | "
                f"human={evicted.human[:40]!r}"
            )

    # ── Config sync ───────────────────────────────────────────────────────────

    def _sync_memory_config(self) -> None:
        """
        Push live GroqConfig values into ConversationMemory.
        Called at the top of every _call_api() so Streamlit sidebar changes
        (e.g. history window slider) take effect immediately.
        """
        self._memory.max_turns = self.config.max_history_turns
        self._memory.system_prompt = self.config.system_prompt

    # ── Dunder helpers ────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        latency_str = (
            f", last_latency={self.last_latency.total_ms:.0f}ms"
            if self.last_latency else ""
        )
        return (
            f"GroqAssistant(model={self.config.model_id!r}, "
            f"turns={self.turn_count}{latency_str})"
        )
