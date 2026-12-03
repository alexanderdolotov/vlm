"""Ask a vision model about one image: JPEG bytes and a prompt in, text out.

  ollama      Ollama's /api/chat (the docker-compose service, or any Ollama server)
  dmr         Docker Model Runner, OpenAI-compatible; uses the GPU on Apple Silicon
  openrouter  OpenRouter, OpenAI-compatible; uploads the image to a third party
"""
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

BACKENDS = ["ollama", "dmr", "openrouter"]


def load_env(path=".env"):
    """Read KEY=value lines into the environment; variables already set win."""
    if not Path(path).exists():
        return
    for line in Path(path).read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and value and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())


def post_json(url, payload, headers=None, timeout=900):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{url} returned {error.code}: {error.read().decode(errors='replace')[:500]}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"cannot reach {url}: {error.reason}") from error


def build_request(backend, model, prompt, image_bytes):
    """Return (url, headers, body) for one question about one image."""
    image = base64.b64encode(image_bytes).decode()
    if backend == "ollama":
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat"
        return url, {}, {
            "model": model, "stream": False, "think": False, "options": {"temperature": 0},
            "messages": [{"role": "user", "content": prompt, "images": [image]}]}
    body = {
        "model": model, "temperature": 0, "max_tokens": 1024,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}}]}]}
    if backend == "dmr":
        base = os.environ.get("MODEL_RUNNER_URL", "http://localhost:12434/engines/v1")
        body["chat_template_kwargs"] = {"enable_thinking": False}
        return base + "/chat/completions", {}, body
    if backend == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (put it in .env)")
        return "https://openrouter.ai/api/v1/chat/completions", {"Authorization": f"Bearer {key}"}, body
    raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")


def ask(backend, model, prompt, image_bytes):
    url, headers, body = build_request(backend, model, prompt, image_bytes)
    reply = post_json(url, body, headers)
    if backend == "ollama":
        return reply["message"]["content"]
    return reply["choices"][0]["message"]["content"] or ""
