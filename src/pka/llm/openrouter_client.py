import json
from collections.abc import AsyncIterator

import httpx

from pka.config import OpenRouterSettings

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterClient:
    def __init__(self, settings: OpenRouterSettings):
        self.settings = settings

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "stream": True,
            "max_completion_tokens": self.settings.max_output_tokens,
        }
        headers = {"Authorization": f"Bearer {self.settings.api_key}"}

        try:
            async with (
                httpx.AsyncClient(timeout=self.settings.timeout_seconds) as client,
                client.stream("POST", ENDPOINT, json=payload, headers=headers) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        return

                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise RuntimeError("OpenRouter reported a stream error.")
                    for choice in chunk.get("choices") or []:
                        if choice.get("finish_reason") == "error":
                            raise RuntimeError("OpenRouter ended the stream with an error.")
                        content = (choice.get("delta") or {}).get("content")
                        if isinstance(content, str) and content:
                            yield content
        except json.JSONDecodeError as error:
            raise RuntimeError("OpenRouter returned invalid stream data.") from error
        except httpx.TimeoutException as error:
            raise RuntimeError("OpenRouter request timed out.") from error
        except httpx.HTTPStatusError as error:
            raise RuntimeError(f"OpenRouter returned HTTP {error.response.status_code}.") from error
        except httpx.RequestError as error:
            raise RuntimeError(f"OpenRouter request failed: {error}") from error

        raise RuntimeError("OpenRouter closed the stream before completing the response.")
