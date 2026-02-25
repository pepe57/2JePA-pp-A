# llm_backends/ollama_client.py
import requests
import time
import json
from typing import Any, Dict, List, Optional

class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "claude-3-opus",
                 timeout: int = 60, max_retries: int = 3, backoff_factor: float = 0.5):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        attempt = 0
        while True:
            try:
                resp = requests.post(self._url(path), json=payload, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                attempt += 1
                if attempt > self.max_retries:
                    raise
                sleep = self.backoff_factor * (2 ** (attempt - 1))
                time.sleep(sleep)

    def complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024,
                 stop: Optional[List[str]] = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = stop
        data = self._post("/v1/completions", payload)
        if "choices" in data and len(data["choices"]) > 0:
            return data["choices"][0].get("text", "") or data["choices"][0].get("message", {}).get("content", "")
        return data.get("text", "")

    def stream_complete(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024):
        payload = {"model": self.model, "prompt": prompt, "temperature": temperature, "max_tokens": max_tokens, "stream": True}
        with requests.post(self._url("/v1/completions"), json=payload, stream=True, timeout=self.timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    text = chunk.get("choices", [{}])[0].get("delta", {}).get("content") or chunk.get("choices", [{}])[0].get("text")
                    if text:
                        yield text
                except Exception:
                    yield line

    def embed(self, texts: List[str]) -> List[List[float]]:
        payload = {"model": self.model, "input": texts, "task": "embeddings"}
        data = self._post("/v1/embeddings", payload)
        if "data" in data:
            return [item.get("embedding", []) for item in data["data"]]
        return data.get("embeddings", [])
