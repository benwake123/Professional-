"""Thin, bounded LLM client (OpenAI or Gemini over HTTPS) with spend tracking.

The model is only ever asked for a judgment/rewrite on structured, trusted
input; its output is validated by deterministic code before use. It has no
tools and no publishing credentials."""
from __future__ import annotations

import base64
import logging
import re
from datetime import datetime

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from hh.config import Settings, get_tuning
from hh.models import AiUsage
from hh.util import utcnow

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    pass


def month_spend(s: Session, now: datetime | None = None) -> float:
    now = now or utcnow()
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return float(s.scalar(select(func.coalesce(func.sum(AiUsage.cost_usd), 0.0)).where(AiUsage.at >= start)) or 0.0)


class AiClient:
    def __init__(self, st: Settings, http: httpx.Client | None = None):
        self.st = st
        self.provider = st.ai_provider.lower()
        self.http = http or httpx.Client(timeout=60)

    @property
    def model(self) -> str:
        return (self.st.openai_text_model if self.provider == "openai" else self.st.gemini_model) or ""

    def complete(self, s: Session, system: str, user: str, purpose: str) -> str:
        tun = get_tuning().ai
        if month_spend(s) >= self.st.ai_monthly_budget_usd:
            raise BudgetExceeded(f"monthly AI budget ${self.st.ai_monthly_budget_usd:.2f} reached")
        if self.provider == "openai":
            r = self.http.post("https://api.openai.com/v1/chat/completions",
                               headers={"Authorization": f"Bearer {self.st.openai_api_key}"},
                               json={"model": self.model, "max_completion_tokens": tun.max_output_tokens,
                                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            d = r.json()
            text = d["choices"][0]["message"]["content"] or ""
            tin, tout = d.get("usage", {}).get("prompt_tokens", 0), d.get("usage", {}).get("completion_tokens", 0)
        elif self.provider == "gemini":
            r = self.http.post(f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                               headers={"x-goog-api-key": self.st.gemini_api_key or ""},
                               json={"systemInstruction": {"parts": [{"text": system}]},
                                     "contents": [{"role": "user", "parts": [{"text": user}]}],
                                     "generationConfig": {"maxOutputTokens": tun.max_output_tokens}})
            r.raise_for_status()
            d = r.json()
            text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
            u = d.get("usageMetadata", {})
            tin, tout = u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)
        else:
            raise RuntimeError("AI_PROVIDER is not configured")
        cost = tin / 1e6 * tun.price_in_per_million + tout / 1e6 * tun.price_out_per_million
        s.add(AiUsage(provider=self.provider, model=self.model, purpose=purpose, tokens_in=tin, tokens_out=tout, cost_usd=cost))
        s.flush()
        return text.strip()


def get_ai_client(st: Settings, http: httpx.Client | None = None) -> AiClient | None:
    if st.ai_provider.lower() == "none" or st.missing("ai"):
        return None
    return AiClient(st, http)


URL_RE = re.compile(r"https?://\S+")
TAG_RE = re.compile(r"#\w+")
MENTION_RE = re.compile(r"@\w[\w.]*")


def validate_caption(candidate: str, base: str, must_include: list[str], limit: int = 2200) -> str | None:
    """Accept an AI rewrite only if it preserves every required fact and adds
    no new links, mentions or excessive hashtags."""
    c = candidate.strip().strip('"')
    if not c or len(c) > limit:
        return None
    low = c.lower()
    if any(m.lower() not in low for m in must_include):
        return None
    if set(URL_RE.findall(c)) - set(URL_RE.findall(base)):
        return None
    if {m.lower() for m in MENTION_RE.findall(c)} - {m.lower() for m in MENTION_RE.findall(base)}:
        return None
    if len(TAG_RE.findall(c)) > 30:
        return None
    return c


SYSTEM = ("You rewrite social media captions for a sports team's Instagram. Keep every fact, link, hashtag and disclosure "
          "exactly as given. Do not invent scores, names, dates or claims. Do not add links or @mentions. Tone: {tone}. "
          "Reply with only the caption text.")


def polish_caption(s: Session, client: AiClient | None, base: str, must_include: list[str], tone: str, limit: int) -> str:
    """Return the AI-polished caption if valid, otherwise the deterministic base."""
    if client is None:
        return base
    try:
        out = client.complete(s, SYSTEM.format(tone=tone), base, "caption_polish")
    except Exception as e:  # noqa: BLE001  budget, network, auth: never block the pipeline
        log.warning("AI caption polish skipped: %s", e)
        return base
    return validate_caption(out, base, must_include, limit) or base


def _vision_model(st: Settings) -> str:
    return (st.openai_vision_model or st.openai_text_model) if st.ai_provider.lower() == "openai" else (st.gemini_model or "")


def complete_vision(self: AiClient, s: Session, system: str, user_text: str, images: list[bytes], purpose: str,
                    max_tokens: int = 500) -> str:
    """Multimodal call: text plus JPEG frames; JSON reply expected. Spend is logged and capped."""
    tun = get_tuning().ai
    if month_spend(s) >= self.st.ai_monthly_budget_usd:
        raise BudgetExceeded(f"monthly AI budget ${self.st.ai_monthly_budget_usd:.2f} reached")
    model = _vision_model(self.st)
    b64 = [base64.b64encode(i).decode() for i in images]
    if self.provider == "openai":
        content = [{"type": "text", "text": user_text}] + [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{x}", "detail": "low"}} for x in b64]
        r = self.http.post("https://api.openai.com/v1/chat/completions",
                           headers={"Authorization": f"Bearer {self.st.openai_api_key}"},
                           json={"model": model, "max_completion_tokens": max_tokens, "response_format": {"type": "json_object"},
                                 "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]})
        r.raise_for_status()
        d = r.json()
        text = d["choices"][0]["message"]["content"] or ""
        tin, tout = d.get("usage", {}).get("prompt_tokens", 0), d.get("usage", {}).get("completion_tokens", 0)
    elif self.provider == "gemini":
        parts = [{"text": user_text}] + [{"inline_data": {"mime_type": "image/jpeg", "data": x}} for x in b64]
        r = self.http.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                           headers={"x-goog-api-key": self.st.gemini_api_key or ""},
                           json={"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": parts}],
                                 "generationConfig": {"maxOutputTokens": max_tokens, "responseMimeType": "application/json"}})
        r.raise_for_status()
        d = r.json()
        text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
        u = d.get("usageMetadata", {})
        tin, tout = u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)
    else:
        raise RuntimeError("AI_PROVIDER is not configured")
    cost = tin / 1e6 * tun.price_in_per_million + tout / 1e6 * tun.price_out_per_million
    s.add(AiUsage(provider=self.provider, model=model, purpose=purpose, tokens_in=tin, tokens_out=tout, cost_usd=cost))
    s.flush()
    return text.strip()


AiClient.complete_vision = complete_vision  # type: ignore[attr-defined]
