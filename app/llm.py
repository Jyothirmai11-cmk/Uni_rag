# rag_fastapi/app/llm.py
import logging
import requests
import time
from .config import settings

logger = logging.getLogger(__name__)


def groq_stream(
    prompt: str,
    api_key: str,
    model: str = None,  # pyright: ignore[reportArgumentType]
    timeout: int = None,  # pyright: ignore[reportArgumentType]
    retries: int = None,  # type: ignore
):
    """
    Streaming Groq chat completions helper.

    Used by streaming endpoints (e.g., /chat). Kept for backward compatibility.
    """
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or settings.LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    timeout = timeout or settings.LLM_TIMEOUT
    retries = retries or settings.LLM_RETRIES
    for attempt in range(retries + 1):
        try:
            with requests.post(
                url, headers=headers, json=payload, stream=True, timeout=timeout
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line and line.startswith(b"data: "):
                        data = line[6:]
                        if data == b"[DONE]":
                            break
                        try:
                            token = data.decode("utf-8")
                            import json

                            obj = json.loads(token)
                            delta = obj["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except Exception:
                            continue
            break
        except Exception as e:
            logger.exception(
                "groq_stream attempt=%s failed error=%s", attempt, e.__class__.__name__
            )
            if attempt == retries:
                raise RuntimeError(f"Groq LLM failed: {str(e)}")
            time.sleep(1.5 * (attempt + 1))


def groq_complete(
    prompt: str,
    api_key: str,
    model: str = None,  # pyright: ignore[reportArgumentType]
    timeout: int = None,  # pyright: ignore[reportArgumentType]
    retries: int = None,  # type: ignore
) -> str: # type: ignore
    """
    Non-streaming Groq chat completion helper.

    Returns the full response text, suitable for webhook-style integrations
    where the caller expects a single JSON payload.
    """
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or settings.LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    timeout = timeout or settings.LLM_TIMEOUT
    retries = retries or settings.LLM_RETRIES

    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            # Concatenate all choice contents (usually just one)
            texts = []
            for choice in data.get("choices", []):
                message = choice.get("message") or {}
                content = message.get("content") or ""
                if content:
                    texts.append(content)
            return "".join(texts).strip()
        except Exception as e:
            logger.exception(
                "groq_complete attempt=%s failed error=%s",
                attempt,
                e.__class__.__name__,
            )
            if attempt == retries:
                raise RuntimeError(f"Groq LLM failed (non-stream): {str(e)}")
            time.sleep(1.5 * (attempt + 1))
