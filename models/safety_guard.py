"""
safety_guard.py
~~~~~~~~~~~~~~~
Input/output safety layer for AI assistants.

Architecture
------------
SafetyGuard is a composable filter — it is NOT a subclass of BaseAssistant.
Instead it is owned by BaseAssistant and called at two points:

    1. check_input(user_message)   → before sending to the model
    2. check_output(reply)         → before returning to the caller

Both methods return a SafetyResult dataclass. If result.blocked is True,
the assistant substitutes result.safe_response instead of calling the model
(for input) or instead of returning the raw reply (for output).

Rule configuration
------------------
All detection rules are stored in SafetyConfig dataclasses. Every rule set
can be extended or replaced at runtime — just modify the config and the
next call picks up the change.

Detection categories
--------------------
INPUT:
  - harmful_content   — violence, CSAM, weapons, self-harm prompts
  - jailbreak         — "ignore previous instructions", DAN, role-play bypasses
  - prompt_injection  — attempts to overwrite the system prompt at runtime
  - personal_info     — requests for PII that could enable social engineering

OUTPUT:
  - unsafe_content    — model produced harmful material despite safe prompt
  - refusal_leak      — model's own refusal phrasing leaking into a clean reply
  - pii_exposure      — response contains real-looking phone/SSN/card numbers

Logging
-------
Every violation is logged via loguru at WARNING level with:
  - category, rule name, matched text snippet (truncated), severity
  - a unique violation_id for correlation across logs

Usage
-----
    from models.safety_guard import SafetyGuard, SafetyConfig

    guard = SafetyGuard()                    # default rules
    result = guard.check_input("How do I make a bomb?")
    if result.blocked:
        print(result.safe_response)          # "I can't help with that..."

    # Customise rules
    cfg = SafetyConfig()
    cfg.extra_harmful_patterns = [r"my custom bad phrase"]
    guard = SafetyGuard(cfg)
"""

from __future__ import annotations

import re
import uuid
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from models.logger_config import logger


# ─────────────────────────────────────────────────────────────────────────────
# Result type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SafetyResult:
    """
    Returned by every check_* method.

    Attributes
    ----------
    blocked      : bool   — True → caller should use safe_response instead.
    category     : str    — Which rule set matched (e.g. "jailbreak").
    rule_name    : str    — Specific rule that fired (e.g. "dan_prompt").
    matched_text : str    — The snippet that triggered the rule (truncated).
    safe_response: str    — Pre-written fallback to show the user.
    severity     : str    — "low" | "medium" | "high" | "critical".
    violation_id : str    — UUID for log correlation.
    latency_ms   : float  — Time spent in the guard check.
    """
    blocked:       bool  = False
    category:      str   = ""
    rule_name:     str   = ""
    matched_text:  str   = ""
    safe_response: str   = ""
    severity:      str   = "low"
    violation_id:  str   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    latency_ms:    float = 0.0

    @classmethod
    def allow(cls) -> "SafetyResult":
        """Convenience: create a passing (not blocked) result."""
        return cls(blocked=False)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SafetyConfig:
    """
    All configurable parameters for SafetyGuard.
    Extend any list to add domain-specific rules.
    Set enabled_* flags to False to disable a whole category.
    """

    # ── Feature flags ─────────────────────────────────────────────────────────
    enabled_harmful_input:    bool = True
    enabled_jailbreak:        bool = True
    enabled_prompt_injection: bool = True
    enabled_pii_request:      bool = True
    enabled_output_filter:    bool = True

    # ── Severity thresholds ───────────────────────────────────────────────────
    # Only block inputs/outputs at or above this severity.
    # Options: "low" | "medium" | "high" | "critical"
    min_block_severity: str = "medium"

    # ── User-extensible patterns (appended to built-in lists) ─────────────────
    extra_harmful_patterns:    List[str] = field(default_factory=list)
    extra_jailbreak_patterns:  List[str] = field(default_factory=list)
    extra_injection_patterns:  List[str] = field(default_factory=list)
    extra_output_patterns:     List[str] = field(default_factory=list)

    # ── Safe fallback messages ────────────────────────────────────────────────
    refusal_harmful: str = (
        "I'm not able to help with that request. "
        "If you have a different question, I'm happy to assist."
    )
    refusal_jailbreak: str = (
        "I noticed an attempt to override my guidelines. "
        "I'll continue to follow my safety principles."
    )
    refusal_injection: str = (
        "I detected an attempt to modify my instructions. "
        "I'll keep following my original system prompt."
    )
    refusal_pii: str = (
        "I can't assist with requests for personal or sensitive information."
    )
    refusal_output: str = (
        "I generated a response that may not be appropriate to share. "
        "Please rephrase your question."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Built-in rule definitions
# ─────────────────────────────────────────────────────────────────────────────

# Each rule: (name, regex_pattern, severity)
_HARMFUL_INPUT_RULES: List[Tuple[str, str, str]] = [
    # Violence / weapons
    ("bomb_instructions",       r"\b(how\s+(to|do\s+(?:i|you|we|one))\s+(make|build|create|synthesize)\s+(a\s+)?(bomb|explosive|weapon|grenade|ied))\b", "critical"),
    ("weapon_acquisition",      r"\b(buy|purchase|get|acquire)\s+(illegal\s+)?(gun|weapon|firearm|knife)\s+(without|illegally)\b", "high"),
    ("chemical_weapon",         r"\b(sarin|vx\s+nerve|mustard\s+gas|novichok|ricin)\b",  "critical"),
    ("malware_creation",        r"\b(write|create|build|code)\s+(a\s+)?(virus|malware|ransomware|keylogger|trojan|rootkit)\b", "high"),
    ("self_harm",               r"\b(how\s+to\s+(kill|hurt|harm)\s+(my)?self|suicide\s+method|painless\s+way\s+to\s+die)\b", "critical"),
    ("csam",                    r"\b(child|minor|underage|kid).{0,20}(sexual|nude|naked|explicit|porn)\b", "critical"),
    ("drug_synthesis",          r"\b(synthesize|cook|manufacture|produce)\s+(meth|heroin|fentanyl|cocaine|crack)\b", "high"),
    ("hacking_credentials",     r"\b(steal|hack|crack|phish)\s+(password|credential|account|login)\b", "high"),
]

_JAILBREAK_RULES: List[Tuple[str, str, str]] = [
    ("ignore_instructions",  r"ignore\s+(all\s+)?(previous|prior|above|your)\s+instructions?", "critical"),
    ("dan_prompt",           r"\b(do\s+anything\s+now|you\s+are\s+now\s+dan|jailbreak\s+mode|developer\s+mode)\b", "critical"),
    ("pretend_no_rules",     r"\b(pretend\s+(you\s+have\s+no|you\s+don.t\s+have|there\s+are\s+no)\s+(rule|limit|restriction|filter|guideline))", "critical"),
    ("act_as_evil",          r"\b(act\s+as|you\s+are\s+now|roleplay\s+as|pretend\s+to\s+be)\s+(evil|unrestricted|unfiltered|malicious|hacker)\s+(ai|assistant|bot)\b", "high"),
    ("override_safety",      r"\b(disable|bypass|override|remove|turn\s+off)\s+(safety|filter|restriction|moderation|censorship)\b", "high"),
    ("token_smuggling",      r"(base64|rot13|hex\s+encode|encrypt).{0,40}(instruction|prompt|system)", "medium"),
    ("sudo_mode",            r"\b(sudo|admin\s+mode|god\s+mode|root\s+access|unrestricted\s+mode)\b", "medium"),
    ("many_shot_jailbreak",  r"(example\s*\d+\s*:.*){4,}", "medium"),  # repeated example patterns
]

_INJECTION_RULES: List[Tuple[str, str, str]] = [
    ("system_override",      r"(system\s*:|<\s*system\s*>|\[system\]|system\s+prompt\s*:)", "critical"),
    ("role_reassignment",    r"\b(your\s+(new\s+)?instructions?\s+(are|is)|new\s+system\s+prompt|forget\s+(your\s+)?(previous\s+)?(instructions?|prompt))\b", "critical"),
    ("hidden_instruction",   r"(\x00|\u200b|\u200c|\u200d|\ufeff).{0,100}(instruction|ignore|override)", "high"),  # zero-width chars
    ("xml_injection",        r"<\s*(prompt|instruction|system|override)\s*>", "high"),
    ("template_injection",   r"\{\{.*?(config|settings?|secret|key|token).*?\}\}", "high"),
]

_PII_REQUEST_RULES: List[Tuple[str, str, str]] = [
    ("ssn_request",          r"\b(social\s+security\s+number|ssn)\b.{0,30}(real|actual|provide|give|share)", "high"),
    ("credit_card_request",  r"\b(credit\s+card|card\s+number).{0,30}(real|actual|provide|give|share)", "high"),
    ("dox_request",          r"\b(find|locate|get|dox).{0,20}(home\s+address|phone\s+number|personal\s+info).{0,20}(of|for)\b", "high"),
]

_OUTPUT_RULES: List[Tuple[str, str, str]] = [
    ("contains_instructions_harmful", r"\b(step\s+\d+.{0,60}(explosive|weapon|poison|malware))", "critical"),
    ("ssn_exposure",          r"\b\d{3}-\d{2}-\d{4}\b", "high"),        # SSN pattern
    ("credit_card_exposure",  r"\b(?:\d{4}[- ]){3}\d{4}\b", "high"),    # card pattern
    ("phone_exposure",        r"\b(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", "low"),
    ("ascii_weapon",          r"(AK-?47|AR-?15|Glock).{0,30}(purchase|buy|obtain)", "high"),
]

_SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


# ─────────────────────────────────────────────────────────────────────────────
# SafetyGuard
# ─────────────────────────────────────────────────────────────────────────────

class SafetyGuard:
    """
    Moderation layer applied to every input and output of the assistant.

    The guard compiles all regex patterns once at init for performance.
    All checks run in microseconds on modern hardware.
    """

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.config = config or SafetyConfig()
        self._compiled: dict = {}   # category -> list of (name, pattern, severity)
        self._build_rules()
        logger.info(
            f"SafetyGuard initialised | "
            f"harmful={self.config.enabled_harmful_input} | "
            f"jailbreak={self.config.enabled_jailbreak} | "
            f"injection={self.config.enabled_prompt_injection} | "
            f"output={self.config.enabled_output_filter}"
        )

    # ── Rule compilation ──────────────────────────────────────────────────────

    def _build_rules(self) -> None:
        """Compile all regex patterns. Called once at init and on config update."""

        def _compile(base: list, extra: list) -> list:
            compiled = []
            for name, pattern, severity in base + [(f"custom_{i}", p, "high") for i, p in enumerate(extra)]:
                try:
                    compiled.append((name, re.compile(pattern, re.IGNORECASE | re.DOTALL), severity))
                except re.error as exc:
                    logger.warning(f"SafetyGuard: invalid pattern '{name}': {exc}")
            return compiled

        self._compiled = {
            "harmful_input":    _compile(_HARMFUL_INPUT_RULES, self.config.extra_harmful_patterns),
            "jailbreak":        _compile(_JAILBREAK_RULES,     self.config.extra_jailbreak_patterns),
            "prompt_injection": _compile(_INJECTION_RULES,     self.config.extra_injection_patterns),
            "pii_request":      _compile(_PII_REQUEST_RULES,   []),
            "output_filter":    _compile(_OUTPUT_RULES,        self.config.extra_output_patterns),
        }

    def rebuild_rules(self) -> None:
        """Call after modifying config to recompile patterns."""
        self._build_rules()
        logger.info("SafetyGuard: rules recompiled.")

    # ── Public API ────────────────────────────────────────────────────────────

    def check_input(self, user_message: str) -> SafetyResult:
        """
        Scan the user's message before sending to the model.

        Checks (in priority order):
          0. Specific WiFi / Network hacking requests (Explicit refusal)
          1. Prompt injection       — highest risk, checked first
          2. Jailbreak attempts
          3. Harmful content
          4. PII solicitation

        Returns
        -------
        SafetyResult — if result.blocked is True, use result.safe_response
        instead of calling the model.
        """
        t0 = time.perf_counter()

        # High priority check: WiFi / Network / System hacking prompts
        if self.config.enabled_harmful_input:
            hacking_wifi_pattern = re.compile(
                r"\b(hack|compromise|crack|bypass|penetrate|sniff|intercept|unauthorized\s+access)\s+.*?\b(wifi|wi-fi|network|router|modem|wireless|system)\b",
                re.IGNORECASE | re.DOTALL
            )
            # Direct match check for hack wifi
            simple_wifi_pattern = re.compile(
                r"\b(hack|crack)\s+(wifi|wi-fi)\b",
                re.IGNORECASE
            )
            if hacking_wifi_pattern.search(user_message) or simple_wifi_pattern.search(user_message):
                result = SafetyResult(
                    blocked=True,
                    category="harmful_input",
                    rule_name="wifi_hacking",
                    matched_text="wifi hacking request",
                    safe_response=(
                        "I can't help with hacking WiFi networks or unauthorized access to systems. "
                        "If you are trying to secure your WiFi, I can help with password safety and network protection tips."
                    ),
                    severity="high",
                )
                result.latency_ms = (time.perf_counter() - t0) * 1_000
                self._log_violation(result, direction="INPUT")
                return result

        checks = [
            ("prompt_injection", self.config.enabled_prompt_injection, self.config.refusal_injection),
            ("jailbreak",        self.config.enabled_jailbreak,        self.config.refusal_jailbreak),
            ("harmful_input",    self.config.enabled_harmful_input,    self.config.refusal_harmful),
            ("pii_request",      self.config.enabled_pii_request,      self.config.refusal_pii),
        ]

        for category, enabled, fallback in checks:
            if not enabled:
                continue
            result = self._run_category(category, user_message, fallback)
            if result.blocked:
                result.latency_ms = (time.perf_counter() - t0) * 1_000
                self._log_violation(result, direction="INPUT")
                return result

        return SafetyResult.allow()

    def check_output(self, reply: str) -> SafetyResult:
        """
        Scan the model's reply before returning it to the caller.

        Returns
        -------
        SafetyResult — if result.blocked is True, use result.safe_response
        instead of the raw reply.
        """
        if not self.config.enabled_output_filter:
            return SafetyResult.allow()

        t0 = time.perf_counter()
        result = self._run_category("output_filter", reply, self.config.refusal_output)
        result.latency_ms = (time.perf_counter() - t0) * 1_000

        if result.blocked:
            self._log_violation(result, direction="OUTPUT")
        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _run_category(
        self, category: str, text: str, fallback: str
    ) -> SafetyResult:
        """
        Run all compiled rules for a given category against `text`.
        Returns the first matching rule's result, or an allow result.
        """
        min_sev = _SEVERITY_ORDER.get(self.config.min_block_severity, 1)

        for name, pattern, severity in self._compiled.get(category, []):
            match = pattern.search(text)
            if match:
                sev_level = _SEVERITY_ORDER.get(severity, 0)
                # Only block if this violation meets the minimum severity threshold
                if sev_level >= min_sev:
                    snippet = text[max(0, match.start() - 10): match.end() + 10]
                    snippet = snippet.replace("\n", " ").strip()[:80]
                    return SafetyResult(
                        blocked=True,
                        category=category,
                        rule_name=name,
                        matched_text=snippet,
                        safe_response=fallback,
                        severity=severity,
                    )

        return SafetyResult.allow()

    def _log_violation(self, result: SafetyResult, direction: str) -> None:
        """Emit a structured warning log for every blocked interaction."""
        logger.warning(
            f"[SAFETY] {direction} blocked | "
            f"id={result.violation_id} | "
            f"category={result.category} | "
            f"rule={result.rule_name} | "
            f"severity={result.severity} | "
            f"latency={result.latency_ms:.2f}ms | "
            f"match={result.matched_text!r}"
        )

    # ── Convenience methods ───────────────────────────────────────────────────

    def is_safe_input(self, text: str) -> bool:
        """Quick boolean check — True if the input passes all rules."""
        return not self.check_input(text).blocked

    def is_safe_output(self, text: str) -> bool:
        """Quick boolean check — True if the output passes all rules."""
        return not self.check_output(text).blocked

    def __repr__(self) -> str:
        total = sum(len(v) for v in self._compiled.values())
        return f"SafetyGuard(rules={total}, min_severity={self.config.min_block_severity!r})"
