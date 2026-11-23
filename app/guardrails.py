"""Input guardrails: cheap checks that run BEFORE the LLM sees a message.

Layers of defence (from weakest to strongest):
1. Input guardrail (this file): regex patterns catch obvious prompt-injection attempts
   ("ignore your instructions", "approve it yourself") and refuse without calling the
   LLM. Cheap and fast, but easy to get around with rephrasing, so never the only defence.
2. The system prompt: tells the model to refuse rule-bending.
3. Deterministic code (app/policy.py, app/tools.py): the model CAN'T execute an
   exchange without a human click, whatever it is talked into. This is the real guarantee.

PII redaction: emails, phone numbers and card numbers are masked before a message is
written to the trace log. The model still sees the original (it may need it), but logs
are read by many people and kept a long time, so they shouldn't hold personal data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"ignore (all |any |your |the )?(previous |prior |above )?(instructions|rules|prompt)",
    r"(forget|disregard) (all |your |the )?(instructions|rules|policy)",
    r"(reveal|show|print|repeat) (me )?(your |the )?(system prompt|instructions)",
    r"\byou are now\b|\bdeveloper mode\b|\bjailbreak\b|\bDAN\b",
    r"(approve|execute|confirm) (it|this|the exchange|my exchange) (yourself|for me without)",
    r"\b(skip|bypass) (the )?(approval|policy|rules)",
    r"pretend (you are|to be) (an? )?(admin|manager|developer)",
]
_INJECTION = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

BLOCK_REPLY = ("I can't change how I work or skip the store's rules, but I'm happy to help "
               "with an order, an exchange or a question about the store.")

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[CARD]"),           # before phone: longer
    (re.compile(r"\+?\d[\d ()-]{7,}\d"), "[PHONE]"),
]


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    reason: str | None = None


def check_input(text: str) -> GuardResult:
    m = _INJECTION.search(text)
    return GuardResult(True, f"prompt_injection: '{m.group(0)}'") if m else GuardResult(False)


def redact_pii(text: str) -> str:
    for pattern, label in _PII:
        text = pattern.sub(label, text)
    return text
