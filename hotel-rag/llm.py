"""
Step 3: the "G" in RAG. Give the LLM only the retrieved hotel profiles and
ask it to recommend from them, returning structured JSON.

OpenAI, Gemini and Groq (LLaMA models) all expose an OpenAI-compatible API,
so one client works for all of them - only base_url, key and model change.
"""
import json
import os
import re
import time

from openai import OpenAI

PROVIDERS = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY",
               "default_model": "gpt-4o-mini"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "default_model": "gemini-2.5-flash"},
    "groq":   {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
               "default_model": "llama-3.1-8b-instant"},
}

SYSTEM_PROMPT = """You are a hotel recommendation assistant for leisure travelers in Europe.

Rules:
1. Recommend ONLY hotels from the CONTEXT below. Never invent hotels or facts.
2. Base every reason on what guests actually wrote in the context.
3. Mention one honest downside per hotel if guests complained about something relevant.
4. If no hotel in the context fits the request, return an empty list and say so in "note".
5. The dataset has no prices. If the user asks about price, say so in "note".
6. Write "why", "downside" and "note" in the same language as the user's request.

Return ONLY valid JSON, no markdown:
{"recommendations": [{"hotel": "<exact name from context>", "why": "<1-2 sentences>",
  "downside": "<short or empty>"}], "note": "<optional short note>"}
Give at most 3 recommendations, best first."""


def build_context(hotels: list[dict]) -> str:
    return "\n\n---\n\n".join(h["text"] for h in hotels)


def parse_json(text: str) -> dict:
    """Models sometimes wrap JSON in ```json fences or add text around it."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {"recommendations": [], "note": "", "parse_error": True, "raw": text}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"recommendations": [], "note": "", "parse_error": True, "raw": text}


class LLM:
    def __init__(self, provider="openai", model=None, temperature=0.2):
        cfg = PROVIDERS[provider]
        key = os.getenv(cfg["key_env"])
        if not key:
            raise RuntimeError(f"Set {cfg['key_env']} (see README)")
        self.client = OpenAI(api_key=key, base_url=cfg["base_url"])
        self.provider = provider
        self.model = model or cfg["default_model"]
        self.temperature = temperature

    @property
    def name(self):
        return f"{self.provider}:{self.model}"

    def recommend(self, query: str, hotels: list[dict]) -> dict:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"CONTEXT:\n{build_context(hotels)}\n\nREQUEST: {query}"},
        ]
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature)
        latency = time.perf_counter() - t0

        result = parse_json(resp.choices[0].message.content or "")
        usage = getattr(resp, "usage", None)
        result["_meta"] = {
            "model": self.name,
            "latency_s": round(latency, 2),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }
        return result


def grounding_check(result: dict, retrieved: list[dict]) -> dict:
    """Did the model recommend only hotels it was actually given? (hallucination check)"""
    allowed = {h["name"].lower() for h in retrieved}
    recs = [r.get("hotel", "") for r in result.get("recommendations", [])]
    invented = [r for r in recs if r.lower() not in allowed]
    return {"n_recs": len(recs), "invented": invented,
            "grounded": len(invented) == 0 and not result.get("parse_error")}
