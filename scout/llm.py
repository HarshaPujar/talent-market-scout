"""LLM access with retry + fallback model for structured output."""
import os
import time

from langchain.chat_models import init_chat_model


class LLMError(RuntimeError):
    """Raised when both primary and fallback models fail to give valid structured output."""


def get_model(fallback: bool = False):
    default = "groq:llama-3.1-8b-instant" if fallback else "groq:llama-3.3-70b-versatile"
    name = os.getenv("LLM_FALLBACK_MODEL" if fallback else "LLM_MODEL", default)
    return init_chat_model(name, temperature=0)


def structured_invoke(schema, messages, attempts: int = 2):
    """Call the model and return a validated `schema` instance.

    Tries the primary model `attempts` times, then the fallback model once. Raises LLMError
    if everything fails, so callers can degrade gracefully instead of crashing the run.
    """
    delay = float(os.getenv("LLM_RETRY_DELAY", "1.0"))
    last_err: Exception | None = None
    for use_fallback in (False, True):
        tries = 1 if use_fallback else attempts
        for i in range(tries):
            try:
                model = get_model(fallback=use_fallback)
                out = model.with_structured_output(schema).invoke(messages)
                if out is None:
                    raise ValueError("model returned no structured output")
                if isinstance(out, dict):
                    out = schema.model_validate(out)
                return out
            except Exception as e:  # malformed output, rate limit, network, bad model name...
                last_err = e
                time.sleep(delay * (i + 1))
    raise LLMError(f"LLM failed after retries and fallback: {last_err}")
