"""Client LLM unifié léger (Ollama local, Gemini API, OpenAI-compatible, Mock) via httpx."""

from __future__ import annotations

import os
import time
from typing import Optional, Protocol


class LLMClient(Protocol):
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str: ...


class MockLLMClient:
    """Synthétiseur déterministe sans appel réseau pour tests unitaires et mode --dry-run."""

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip()]
        sources = [ln for ln in lines if ln.startswith("[SOURCE_")]
        if not sources:
            return "Information absente du corpus actif."
        bullets = []
        for idx, src in enumerate(sources[:3], start=1):
            tag = src.split("]", 1)[0].lstrip("[")
            excerpt = src.split("]", 1)[1].strip()[:220] if "]" in src else src[:220]
            bullets.append(f"- Selon les dispositions applicables [{tag}] : {excerpt}")
        return (
            "Synthèse juridique fondée sur le corpus actif (mode hors-ligne) :\n\n"
            + "\n".join(bullets)
        )


class OllamaLLMClient:
    """Client HTTP vers un serveur Ollama local (http://localhost:11434)."""

    def __init__(self, model: str = "qwen2.5:7b", base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        import httpx

        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data["message"]["content"]).strip()


class GeminiRESTClient:
    """Client HTTP direct vers l'API Gemini (nécessite GEMINI_API_KEY)."""

    def __init__(self, model: str = "gemini-3.5-flash", api_key: Optional[str] = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Variable d'environnement GEMINI_API_KEY manquante pour provider='gemini'.")

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        import httpx

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        data = {}
        with httpx.Client(timeout=120.0) as client:
            for attempt in range(6):
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 502, 503, 504) and attempt < 5:
                    retry_after = resp.headers.get("retry-after")
                    wait_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(45.0, 8.0 * (attempt + 1))
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
        candidates = data.get("candidates", [])
        if not candidates:
            return "Information absente du corpus actif."
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()


class OpenAICompatibleClient:
    """Client HTTP OpenAI-compatible (OpenAI, Groq, Mistral, OpenRouter, DeepSeek)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise ValueError("Variable d'environnement OPENAI_API_KEY manquante pour provider='openai'.")

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        import httpx

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()


def build_llm_client(
    provider: str = "ollama",
    model: str = "qwen2.5:7b",
    ollama_base_url: str = "http://localhost:11434",
) -> LLMClient:
    """Fabrique le client LLM adapté au fournisseur choisi."""
    prov = provider.lower().strip()
    if prov == "mock":
        return MockLLMClient()
    if prov == "ollama":
        return OllamaLLMClient(model=model, base_url=ollama_base_url)
    if prov == "gemini":
        return GeminiRESTClient(model=model)
    if prov == "openai":
        return OpenAICompatibleClient(model=model)
    raise ValueError(f"Fournisseur LLM non supporté : {provider} (attendu: ollama, gemini, openai, mock)")
