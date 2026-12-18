"""LLM 연결.

- 대화(도구 사용): Anthropic Claude. 인증은 ANTHROPIC_API_KEY(.env 가능) 또는 `ant auth login` 프로필.
- 문서 검색 임베딩: Anthropic에는 임베딩 API가 없어 Gemini 임베딩을 쓴다(.env의 GEMINI_API_KEY).
"""
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

CHAT_MODEL = os.environ.get("CHAT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("CHAT_EFFORT", "low")  # 짧은 질의응답이라 low부터 시작한다
EMBED_MODEL = "gemini-embedding-001"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

_claude = None
_gemini = None


def claude() -> anthropic.Anthropic:
    """SDK가 429·5xx·연결 오류를 알아서 재시도한다(기본 2회, 여기서는 4회)."""
    global _claude
    if _claude is None:
        _claude = anthropic.Anthropic(max_retries=4)
    return _claude


def gemini_embeddings():
    global _gemini
    if _gemini is None:
        from openai import OpenAI
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError(".env에 GEMINI_API_KEY가 없습니다(문서 검색 임베딩용).")
        _gemini = OpenAI(api_key=key, base_url=GEMINI_BASE_URL, timeout=60, max_retries=4)
    return _gemini
