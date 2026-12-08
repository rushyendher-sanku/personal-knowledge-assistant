import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} must be a positive integer.") from None
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


@dataclass(frozen=True)
class OpenRouterSettings:
    api_key: str = field(repr=False)
    model: str
    timeout_seconds: int
    max_output_tokens: int

    @classmethod
    def from_env(cls) -> "OpenRouterSettings":
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        model = os.getenv("OPENROUTER_LLM_MODEL", "").strip()
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")
        if not model:
            raise ValueError("OPENROUTER_LLM_MODEL is not set.")
        return cls(
            api_key=api_key,
            model=model,
            timeout_seconds=_positive_int("OPENROUTER_TIMEOUT_SECONDS", 60),
            max_output_tokens=_positive_int("MAX_LLM_OUTPUT_TOKENS", 4096),
        )
