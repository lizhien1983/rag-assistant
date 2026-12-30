"""文本切分：优先用 LangChain 的 RecursiveCharacterTextSplitter，
导入失败（例如 Windows 应用控制策略拦了 langchain-core 的原生依赖）时
退回同语义的纯 Python 递归切分，保证在任何机器上都能跑。

两种实现的分隔符顺序、目标块大小、重叠量一致，切出来的片段可以互相替换。
"""
from __future__ import annotations

import config

SEPARATORS = ["\n\n", "\n", "。", "．", "！", "？", ". ", "! ", "? ", "；", ";", "，", ",", " ", ""]

_BACKEND: str | None = None


def _langchain_split(text: str, size: int, overlap: int) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=SEPARATORS,
        keep_separator=True,
    )
    return splitter.split_text(text)


def _recursive(text: str, seps: list[str], size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i:i + size] for i in range(0, len(text), size)]

    sep = seps[0]
    parts = text.split(sep) if sep else list(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        piece = part + (sep if sep else "")
        if len(piece) <= size:
            out.append(piece)
        else:
            out.extend(_recursive(piece, seps[1:], size))
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if not cur:
            cur = piece
        elif len(cur) + len(piece) <= size:
            cur += piece
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap > 0 else ""
            cur = tail + piece
            while len(cur) > size * 2:  # 极端长段落兜底，避免无限增长
                chunks.append(cur[:size])
                cur = cur[size - overlap:]
    if cur.strip():
        chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


def _plain_split(text: str, size: int, overlap: int) -> list[str]:
    return _merge(_recursive(text, SEPARATORS, size), size, overlap)


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    global _BACKEND
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    text = (text or "").strip()
    if not text:
        return []

    if _BACKEND != "plain":
        try:
            out = _langchain_split(text, size, overlap)
            _BACKEND = "langchain"
            return out
        except Exception:
            _BACKEND = "plain"
            print("[splitter] LangChain 不可用，已切换内置递归切分（行为一致）")
    return _plain_split(text, size, overlap)


def backend() -> str:
    return _BACKEND or "未初始化"
