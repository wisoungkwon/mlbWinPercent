"""챗봇 평가.

    python src/chatbot/evaluate.py              # 개발용 30문제
    python src/chatbot/evaluate.py --final      # 시험용 20문제(한 번만. 커밋 후에만 실행)

채점
- 내용: must_include의 각 묶음에서 하나 이상이 답에 들어가야 한다.
  기록·예측 질문의 숫자는 답에 나온 숫자와 값으로 비교한다. 앞뒤에 다른 숫자가 붙으면 다른 숫자로 보고,
  소수는 마지막 자리 1단위까지 차이를 허용한다(예: 8.89 ↔ 8.9). 설명·거절 질문은 글자 포함 여부로 본다.
- 도구: expected_tool을 한 번 이상 썼는지. 거절 질문은 도구 사용을 따지지 않는다.
- 정답: 내용과 도구가 모두 맞을 때.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chatbot.agent import ask, default_tools
from chatbot.llm import CHAT_MODEL, EFFORT

QUESTIONS = ROOT / "eval" / "chatbot_questions.json"
RESULT_DIR = ROOT / "eval" / "results"
FINAL_PATH = RESULT_DIR / "test_final.json"
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def numbers_in(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?(?![\d])", text.replace(",", ""))]


def matches(candidate: str, answer: str, numeric: bool = True) -> bool:
    if numeric and NUM.match(candidate):
        decimals = len(candidate.split(".")[1]) if "." in candidate else 0
        tol = 10 ** -decimals if decimals else 0
        target = float(candidate)
        return any(abs(n - target) <= tol + 1e-9 for n in numbers_in(answer))
    return candidate.lower() in answer.lower()


def grade(item: dict, answer: str, trace: list) -> dict:
    numeric = item["category"] in ("stats", "predict")
    missing = [g for g in item["must_include"] if not any(matches(c, answer, numeric) for c in g)]
    used = [t["tool"] for t in trace]
    tool_ok = item["expected_tool"] is None or item["expected_tool"] in used
    return {"content_ok": not missing, "tool_ok": tool_ok, "correct": not missing and tool_ok,
            "missing": missing, "tools_used": used}


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="시험용 20문제를 한 번만 평가")
    parser.add_argument("--only", nargs="*", help="개발용 중 일부 id만")
    args = parser.parse_args()

    if args.final:
        if FINAL_PATH.exists():
            raise SystemExit(f"이미 평가했습니다: {FINAL_PATH}")
        if git("status", "--porcelain"):
            raise SystemExit("커밋하지 않은 변경이 있습니다. 먼저 커밋하세요.")
    split = "test" if args.final else "dev"
    items = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["split"] == split]
    if args.only:
        items = [q for q in items if q["id"] in args.only]

    tools = default_tools()
    rows = []
    for q in items:
        r = ask(q["question"], tools)
        g = grade(q, r.answer, r.trace)
        rows.append({"id": q["id"], "category": q["category"], "question": q["question"], "answer": r.answer,
                     "seconds": round(r.seconds, 1), "error": r.error, "usage": r.usage, **g,
                     "trace": [{"tool": t["tool"], "args": t["args"]} for t in r.trace]})
        mark = "O" if g["correct"] else "X"
        print(f"{mark} {q['id']} {r.seconds:5.1f}s {q['question'][:40]}", flush=True)
        if not g["correct"]:
            print(f"    답: {r.answer[:200]}")
            print(f"    빠진 것: {g['missing']} / 도구: {g['tools_used']} {('/ 오류: ' + r.error) if r.error else ''}")

    summary = {"split": split, "model": CHAT_MODEL, "effort": EFFORT,
               "commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain")),
               "date": datetime.now().isoformat(timespec="seconds"), "n": len(rows),
               "correct": sum(r["correct"] for r in rows),
               "by_category": {c: f"{sum(r['correct'] for r in rows if r['category'] == c)}/"
                                  f"{sum(r['category'] == c for r in rows)}"
                               for c in dict.fromkeys(r["category"] for r in rows)},
               "avg_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 1),
               "tokens": {k: sum(r["usage"].get(k, 0) for r in rows) for k in ("input", "output", "cache_read", "cache_write")}}
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = FINAL_PATH if args.final else RESULT_DIR / f"dev_{CHAT_MODEL}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
