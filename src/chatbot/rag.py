"""작은 RAG: docs/chatbot_knowledge의 문서를 제목(##) 단위로 나눠 임베딩하고, 질문과 가까운 조각을 찾는다."""
import hashlib
import json
from pathlib import Path

import numpy as np

from chatbot.llm import EMBED_MODEL, gemini_embeddings

ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = ROOT / "docs" / "chatbot_knowledge"
INDEX_PATH = ROOT / "data" / "processed" / "doc_index.json"


def chunks() -> list[dict]:
    out = []
    for path in sorted(DOC_DIR.glob("*.md")):
        title, section, lines = "", None, []
        for line in path.read_text(encoding="utf-8").splitlines() + ["## "]:
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if section and "".join(lines).strip():
                    text = "\n".join(lines).strip()
                    out.append({"source": f"{path.name} · {section}", "text": f"[{title} - {section}]\n{text}"})
                section, lines = line[3:].strip(), []
            elif section:
                lines.append(line)
    return out


def _embed(texts: list[str]) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), 50):
        r = gemini_embeddings().embeddings.create(model=EMBED_MODEL, input=texts[i:i + 50])
        vecs += [d.embedding for d in r.data]
    v = np.array(vecs, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class DocIndex:
    def __init__(self):
        self.items = chunks()
        digest = hashlib.sha256(json.dumps([c["text"] for c in self.items], ensure_ascii=False).encode()).hexdigest()
        cached = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else {}
        if cached.get("digest") == digest and cached.get("model") == EMBED_MODEL:
            self.vectors = np.array(cached["vectors"])
        else:  # 문서가 바뀌었을 때만 다시 임베딩한다
            self.vectors = _embed([c["text"] for c in self.items])
            INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
            INDEX_PATH.write_text(json.dumps({"digest": digest, "model": EMBED_MODEL,
                                              "vectors": self.vectors.round(6).tolist()}), encoding="utf-8")

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = _embed([query])[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [{**self.items[i], "score": round(float(scores[i]), 3)} for i in top]
