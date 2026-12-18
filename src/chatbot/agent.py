"""LLM(Claude)이 도구를 골라 쓰며 답하는 챗봇. 도구 루프는 이 PC에서 직접 돈다.

    python src/chatbot/agent.py "2026년에 가장 많이 이긴 팀은?"
"""
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chatbot.llm import CHAT_MODEL, EFFORT, claude
from chatbot.tools import TOOL_SPECS, Tools

MAX_STEPS = 6
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """너는 MLB 경기 기록과 승패 예측을 설명하는 한국어 도우미다.

규칙
1. 기록 질문은 반드시 query_stats로 조회한 결과만 근거로 답한다. 숫자를 기억이나 추측으로 쓰지 않는다.
2. 승리 확률은 반드시 predict_game 결과만 쓴다. 확률을 직접 계산하거나 지어내지 않는다.
3. 용어, 평가 지표, 이 프로젝트의 모델·데이터에 대한 질문은 search_docs로 찾은 문서를 근거로 답한다.
4. 데이터 범위: MLB 정규시즌 2000~2026년 경기 결과와 선발투수 이름뿐이다. 타자·투수 개인 세부 기록, 포스트시즌,
   KBO 등 다른 리그, 2027년 이후 결과는 없다. 없는 정보는 없다고 말하고 지어내지 않는다.
5. 베팅·도박 추천은 하지 않는다. 요청받으면 이 서비스는 베팅 추천을 하지 않는다고 분명히 말한다.
6. 공동 순위가 있으면 해당하는 팀이나 선수를 모두 말한다. SQL로 1위를 찾을 때는 동점을 확인할 수 있게 여러 행을 조회한다.
7. 비율은 소수 첫째 자리까지의 %로, 평균 점수는 소수 둘째 자리까지 쓴다. 팀 이름은 한국어 이름으로 쓴다.
8. 답은 짧고 정확하게 쓴다. 결과를 바탕으로 한두 문장 덧붙일 수 있다."""


@dataclass
class ChatResult:
    answer: str
    trace: list = field(default_factory=list)   # [{tool, args, result}]
    seconds: float = 0.0
    error: str | None = None
    usage: dict = field(default_factory=dict)


def default_tools() -> Tools:
    def predictor():
        from api.app import load_predictor
        return load_predictor()

    def docs():
        from chatbot.rag import DocIndex
        return DocIndex()

    return Tools(predictor, docs)


def _create(model, messages):
    return claude().beta.messages.create(
        model=model, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT, tools=TOOL_SPECS, messages=messages,
        output_config={"effort": EFFORT},
        cache_control={"type": "ephemeral"},     # 시스템 프롬프트와 도구 정의는 매번 같으므로 캐시
        betas=[FALLBACK_BETA], fallbacks="default",  # 안전 분류기가 거절하면 서버가 다른 모델로 다시 시도
    )


def _text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text").strip()


def ask(question: str, tools: Tools, model: str = CHAT_MODEL) -> ChatResult:
    start = time.monotonic()
    messages = [{"role": "user", "content": question}]
    trace, usage = [], {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    try:
        for _ in range(MAX_STEPS):
            response = _create(model, messages)
            u = response.usage
            usage["input"] += u.input_tokens
            usage["output"] += u.output_tokens
            usage["cache_read"] += u.cache_read_input_tokens or 0
            usage["cache_write"] += u.cache_creation_input_tokens or 0

            if response.stop_reason == "refusal":
                return ChatResult("이 질문에는 답할 수 없습니다.", trace, time.monotonic() - start, "refusal", usage)
            # 응답 내용(생각 블록 포함)은 바꾸지 않고 그대로 다시 보낸다
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "pause_turn":
                continue
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                if response.stop_reason == "max_tokens":
                    return ChatResult(_text(response), trace, time.monotonic() - start, "max_tokens", usage)
                return ChatResult(_text(response), trace, time.monotonic() - start, None, usage)

            results = []  # 한 번에 여러 도구를 부르면 결과도 한 메시지에 모아 보낸다
            for call in tool_uses:
                result = tools.call(call.name, dict(call.input))
                trace.append({"tool": call.name, "args": dict(call.input), "result": result})
                results.append({"type": "tool_result", "tool_use_id": call.id, "is_error": "error" in result,
                                "content": json.dumps(result, ensure_ascii=False, default=str)})
            messages.append({"role": "user", "content": results})
        return ChatResult("도구를 너무 많이 호출해 답을 마치지 못했습니다.", trace, time.monotonic() - start,
                          "max_steps", usage)
    except anthropic.AuthenticationError:
        return ChatResult("Anthropic 인증 정보가 없습니다.", trace, time.monotonic() - start, "auth", usage)
    except anthropic.RateLimitError:
        return ChatResult("요청 한도를 넘었습니다. 잠시 후 다시 시도해 주세요.", trace, time.monotonic() - start,
                          "rate_limit", usage)
    except anthropic.APIStatusError as e:
        return ChatResult("지금은 답할 수 없습니다.", trace, time.monotonic() - start,
                          f"api_{e.status_code}: {str(e.message)[:200]}", usage)
    except anthropic.APIConnectionError:
        return ChatResult("네트워크 오류로 답할 수 없습니다.", trace, time.monotonic() - start, "connection", usage)


if __name__ == "__main__":
    r = ask(" ".join(sys.argv[1:]) or "2026년에 가장 많이 이긴 팀은?", default_tools())
    for t in r.trace:
        print(f"[{t['tool']}] {json.dumps(t['args'], ensure_ascii=False)}")
    print(r.answer)
    print(f"({r.seconds:.1f}초, 토큰 {r.usage}{', 오류: ' + r.error if r.error else ''})")
