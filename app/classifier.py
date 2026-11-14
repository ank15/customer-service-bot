"""Customer message classifier: sentiment + request type + urgency.

Why a separate model call instead of letting the agent "notice" sentiment?
- It gives a structured, loggable label for every message -> analytics, routing,
  escalation rules, and an eval with accuracy / confusion matrix.
- It can use a smaller, faster model than the agent (model routing).
- Structured outputs: we pass a JSON schema, and the provider constrains
  generation so the output is valid JSON matching it. Pydantic then validates it.
- It works with any provider (Ollama locally, Groq in the cloud) via app.llm.

The classifier must NEVER break the chat: on any failure it returns a
low-confidence "other" label and the conversation continues.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app import config
from app.llm import LLM_ERRORS, Provider, Usage, get_provider

log = logging.getLogger(__name__)

Sentiment = Literal["positive", "neutral", "frustrated", "angry"]
RequestType = Literal[
    "exchange", "return_refund", "order_status", "product_question",
    "complaint", "human_request", "greeting_smalltalk", "other",
]
Urgency = Literal["low", "medium", "high"]


class Classification(BaseModel):
    # Rationale comes FIRST: the model writes its reasoning before committing to
    # labels, which tends to improve accuracy (a mini chain-of-thought).
    # max_length is enforced by constrained decoding: the model physically can't
    # write an essay here (it tried: one run produced 209K characters).
    rationale: str = Field(max_length=200, description="At most 20 words.")
    sentiment: Sentiment
    request_type: RequestType
    urgency: Urgency
    confidence: float = Field(ge=0.0, le=1.0,
                              description="0.0-1.0, how sure you are about request_type.")


SYSTEM_PROMPT = """\
You label messages sent to an online clothing store's support chat.
Label the LATEST customer message; earlier turns are context only.
Reply with JSON only.

sentiment
- positive: happy, thankful
- neutral: matter-of-fact, polite
- frustrated: annoyed or disappointed but calm ("this is the second time...", "ugh", \
"still no reply")
- angry: ANY of: shouting in ALL CAPS, insults, ultimatums or threats (dispute the charge, \
leave, bad reviews), curt demands ("Now.", "TODAY"), words like "ridiculous" or \
"unacceptable". Being polite otherwise does NOT make it frustrated.

request_type
- exchange: swap an item for another size/color/model
- return_refund: send back for money back, or asking about a refund
- order_status: where is my order, delivery date, tracking
- product_question: sizing, materials, stock, product details (no existing order problem)
- complaint: unhappy about service/quality without a concrete exchange/return ask
- human_request: explicitly wants a person/agent/manager
- greeting_smalltalk: hi, thanks, bye, approval words like "yes", "ok go ahead"
- other: anything else, off-topic, or unclear

urgency
- high: angry, time-critical (event soon), or repeated failures
- medium: has a concrete problem to solve now
- low: browsing, general questions, pleasantries

If a message fits two request types, pick the customer's main goal \
(e.g. "this shirt is too small, can I get a medium?" -> exchange, not complaint).

Examples:
"hi! my tee is too small, can I swap it for a large?" -> neutral, exchange, medium
"WHERE IS MY ORDER?? 3 weeks!!! never shopping here again" -> angry, order_status, high
"do the trail runners fit true to size?" -> neutral, product_question, low
"let me talk to a real person" -> frustrated, human_request, medium
"thank you so much, that was quick!" -> positive, greeting_smalltalk, low
"""


@dataclass
class ClassifierResult:
    label: Classification
    usage: Usage = field(default_factory=Usage)
    error: str | None = None

    def to_dict(self) -> dict:
        return {**self.label.model_dump(), "error": self.error, "usage": self.usage.to_dict()}


FALLBACK = Classification(rationale="classifier unavailable", sentiment="neutral",
                          request_type="other", urgency="medium", confidence=0.0)


def _format_input(message: str, history: list[tuple[str, str]] | None) -> str:
    lines = [f"{role}: {text}" for role, text in (history or [])[-4:]]  # last few turns
    context = "\n".join(lines) if lines else "(none)"
    return f"<context>\n{context}\n</context>\n\n<latest_customer_message>\n{message}\n" \
           f"</latest_customer_message>"


def classify(message: str, history: list[tuple[str, str]] | None = None,
             provider: Provider | None = None, model: str | None = None) -> ClassifierResult:
    """Classify the latest customer message. `history` is [(role, text), ...]."""
    provider = provider or get_provider()
    model = model or config.model_for("classifier", provider.name)
    try:
        response = provider.chat(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": _format_input(message, history)}],
            model=model,
            schema=Classification.model_json_schema(),  # constrained JSON output
            max_tokens=400,      # hard output cap: a stuck model can't run forever
            temperature=0,       # deterministic -> reproducible evals
            reasoning="off",     # labeling is easy: skip slow reasoning
        )
    except LLM_ERRORS as e:        # server down, model missing, rate limit, ...
        log.warning("classifier failed: %s", e)
        return ClassifierResult(FALLBACK, error=type(e).__name__)
    try:
        return ClassifierResult(Classification.model_validate_json(response.text),
                                response.usage)
    except ValidationError as e:   # truncated JSON (hit max_tokens) or out-of-range values
        log.warning("classifier output invalid (%s): %s", response.finish_reason, e)
        return ClassifierResult(FALLBACK, response.usage, error="ValidationError")


if __name__ == "__main__":
    import json
    import sys

    text = " ".join(sys.argv[1:]) or "My shoes are too small and I need a size 10 before Friday!"
    print(json.dumps(classify(text).to_dict(), indent=2))
