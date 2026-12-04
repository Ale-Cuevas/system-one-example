"""Constants and settings. Settings can be overridden with environment variables."""

import os
from pathlib import Path

# Constant answers that skip the LLM (text from the spec). The agent answers only in Spanish.
NOT_APPLICABLE_MESSAGE = "No puedo responder a esta pregunta, haz otra."
CLARIFICATION_MESSAGE = "No estoy seguro de qué me preguntas. ¿Puedes reformularlo o dar más detalles?"
ROUTER_ERROR_MESSAGE = "Algo ha salido mal, inténtalo de nuevo."

# Router (Strands Decider 2B served locally).
ROUTER_URL = os.environ.get("S1_ROUTER_URL", "http://127.0.0.1:8000")
ROUTER_TIMEOUT_S = float(os.environ.get("S1_ROUTER_TIMEOUT_S", "30"))
ROUTER_RETRIES = 1
# Tokenizer used to estimate the decider's input tokens (tokenizer files only, no weights).
# Empty turns the estimate off.
DECIDER_TOKENIZER_ID = os.environ.get(
    "S1_DECIDER_TOKENIZER_ID", "StrandsAgents/strands-decider-2B-hobson-v19"
)

# LLM router (the baseline the decider is compared with): same model as the final LLM.
# Second LLM baseline: the base model the decider is fine-tuned from (Qwen3.5-2B), not the final LLM.
ROUTER_LLM_QWEN35_MODEL_ID = os.environ.get("S1_ROUTER_LLM_QWEN35_MODEL_ID", "Qwen/Qwen3.5-2B-Base")
ROUTER_LLM_MAX_NEW_TOKENS = int(os.environ.get("S1_ROUTER_LLM_MAX_NEW_TOKENS", "10"))

# PLACEHOLDER: tune on a labelled question set (30-50 per route) before trusting it.
CONFIDENCE_THRESHOLD = float(os.environ.get("S1_CONFIDENCE_THRESHOLD", "0.3"))

# Final LLM (local Hugging Face model, CPU).
LLM_MODEL_ID = os.environ.get("S1_LLM_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_MAX_NEW_TOKENS = int(os.environ.get("S1_LLM_MAX_NEW_TOKENS", "200"))

# Mock calendar data.
CALENDAR_CSV = Path(
    os.environ.get("S1_CALENDAR_CSV", Path(__file__).parent / "data" / "calendar.csv")
)
