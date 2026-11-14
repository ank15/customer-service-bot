"""Central configuration: paths, store policy constants, and the clock.

Keeping policy numbers here (not inside prompts) is deliberate: the model can
*read* the policy, but only Python code *enforces* it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # secrets like GROQ_API_KEY live in .env (gitignored), never in code
DB_PATH = Path(os.environ.get("SHOPASSIST_DB", ROOT / "shopassist.db"))
SEED_PATH = ROOT / "app" / "data" / "seed.json"


@dataclass(frozen=True)
class PolicyConfig:
    exchange_window_days: int = 30          # days after delivery, inclusive
    max_exchanges_per_item: int = 1
    human_review_order_total_cents: int = 50_000   # orders over $500 need a human
    frequent_exchange_count: int = 3        # this many exchanges...
    frequent_exchange_lookback_days: int = 90      # ...in this window -> human review


POLICY = PolicyConfig()

# ---------------------------------------------------------------- models
# Provider switch: one setting picks where the LLM runs.
#   ollama -> free local open-weight model on this machine (unlimited, offline, slower)
#   groq   -> free cloud tier with much larger open models (rate-limited, needs GROQ_API_KEY)
# Override any model with SHOPASSIST_AGENT_MODEL / SHOPASSIST_CLASSIFIER_MODEL.
PROVIDER = os.environ.get("SHOPASSIST_PROVIDER", "ollama").lower()

DEFAULT_MODELS = {
    "ollama": {"agent": "qwen3:4b", "classifier": "qwen3:4b"},
    "groq": {"agent": "openai/gpt-oss-120b", "classifier": "openai/gpt-oss-20b"},
}

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def model_for(role: str, provider: str | None = None) -> str:
    """Model id for a role ('agent' | 'classifier') on a provider, honoring env overrides."""
    provider = provider or PROVIDER
    override = os.environ.get(f"SHOPASSIST_{role.upper()}_MODEL")
    return override or DEFAULT_MODELS[provider][role]


def today() -> date:
    """The store's notion of 'today'. Override with SHOPASSIST_TODAY=YYYY-MM-DD
    so tests and evals are reproducible."""
    override = os.environ.get("SHOPASSIST_TODAY")
    return date.fromisoformat(override) if override else date.today()
