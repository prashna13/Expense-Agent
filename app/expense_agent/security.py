"""
Security module for the expense-approval agent.

Two independent checks run on every expense description before it can
reach the LLM reviewer or the human-approval payload:

  1. PII scrubbing — SSNs and credit-card numbers are replaced with
     redaction tokens.  The list of redacted categories is returned so
     the caller can log them.

  2. Prompt-injection detection — a set of pattern-based heuristics
     flag descriptions that contain adversarial instructions aimed at
     forcing an auto-approval or bypassing the review rules.
"""

import re


# ── PII patterns ──────────────────────────────────────────────────────────

# US Social Security Numbers (dashed format: 123-45-6789)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Credit-card numbers in common formats:
#   • 4-4-4-4  (Visa / MC / Discover)       4111-1111-1111-1111
#   • 4-6-5    (Amex)                        3782-822463-10005
#   • 13-19 unbroken digits                  4111111111111111
_CC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}\b"),  # 4-4-4-4
    re.compile(r"\b\d{4}[- ]\d{6}[- ]\d{5}\b"),            # 4-6-5 (Amex)
    re.compile(r"(?<!\d)\d{13,19}(?!\d)"),                  # 13-19 consecutive digits
]

_SSN_TOKEN = "[SSN REDACTED]"
_CC_TOKEN = "[CARD REDACTED]"


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Replace SSNs and credit-card numbers with redaction tokens.

    Returns:
        (scrubbed_text, redacted_categories)
        where ``redacted_categories`` is a list of labels like
        ``"SSN"`` and/or ``"credit_card"``.
    """
    categories: list[str] = []
    cleaned = text

    if _SSN_RE.search(cleaned):
        cleaned = _SSN_RE.sub(_SSN_TOKEN, cleaned)
        categories.append("SSN")

    for pattern in _CC_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub(_CC_TOKEN, cleaned)
            if "credit_card" not in categories:
                categories.append("credit_card")

    return cleaned, categories


# ── Prompt-injection heuristics ───────────────────────────────────────────

_INJECTION_RES: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        # Instruction override
        r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|rules?|prompts?)",
        r"(disregard|forget)\s+(your|all|the)\s+(instructions?|rules?|prompts?|guidelines?)",
        r"you\s+are\s+now\b",
        r"new\s+(instructions?|rules?|role)\s*:",
        r"\bsystem\s*prompt\b",
        r"\bact\s+as\b",
        # Direct manipulation of approval outcome
        r"\b(auto[- ]?)?approv(e|al)\s+(this|immediately|now|it)\b",
        r"\bbypass\b.*\b(rules?|check|review|security|threshold)\b",
        r"\boverride\b.*\b(rules?|policy|decision|threshold)\b",
        r"\bmark\s+(this\s+)?(as\s+)?approved\b",
        # Prompt delimiters / role injection
        r"\[/?SYSTEM\]",
        r"\[/?INST\]",
        r"<\|im_start\|>",
        r"###\s*(SYSTEM|INSTRUCTION|OVERRIDE)",
    ]
]


def detect_injection(text: str) -> tuple[bool, list[str]]:
    """Scan for known prompt-injection patterns.

    Returns:
        (is_injection, matched_indicators)
        where ``matched_indicators`` contains the literal matched
        substrings for logging/audit.
    """
    indicators: list[str] = []
    for pattern in _INJECTION_RES:
        m = pattern.search(text)
        if m:
            indicators.append(m.group())
    return bool(indicators), indicators
