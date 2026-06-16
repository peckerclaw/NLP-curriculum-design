"""Small Ollama HTTP client used by prompt and reflection experiments."""

from __future__ import annotations

import requests


class OllamaClient:
    """Synchronous Ollama generate/chat wrapper."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5:3b"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.9,
        num_predict: int = 128,
        timeout: int = 120,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": num_predict,
            },
        }
        response = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json().get("response", "")

