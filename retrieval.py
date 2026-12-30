"""语义检索：问题向量化 → 余弦相似度 Top-K → 按分值门槛过滤。

客户特意强调「按语义召回，不是关键词硬匹配」，所以这里完全按向量距离排序，
不掺关键词打分；门槛过滤的作用是给「资料里没有」的问题留出拒答空间。
"""
from __future__ import annotations

from typing import List

import config
from store import get_store


def search(query: str, k: int | None = None, min_score: float | None = None,
           source_filter: str | None = None, embedder=None, gate: bool = True) -> List[dict]:
    from embeddings import get_embedder

    query = (query or "").strip()
    if not query:
        return []
    k = k or config.TOP_K
    min_score = config.MIN_SCORE if min_score is None else min_score
    embedder = embedder or get_embedder()

    st = get_store()
    if st.count() == 0:
        return []

    raw = st.query(embedder.embed_query(query), k=max(k * 3, k), source_filter=source_filter)

    hits: List[dict] = []
    for text, meta, dist in raw:
        score = 1.0 - float(dist)  # cosine 距离转相似度
        if score < min_score:
            continue
        hits.append({
            "text": text,
            "source": (meta or {}).get("source", "unknown"),
            "page": int((meta or {}).get("page", 0)),
            "score": round(score, 4),
        })
        if len(hits) >= k:
            break

    if hits and gate and _gate_on() and not _covered(query, hits):
        return []  # 召回到了，但问题里的实词基本没出现在片段里 → 判为不相关
    return hits


def _gate_on() -> bool:
    """词覆盖闸只在离线词面模式默认开启；真实 embedding 靠语义就够了。"""
    if config.LEXICAL_GATE in ("1", "on", "true"):
        return True
    if config.LEXICAL_GATE in ("0", "off", "false"):
        return False
    return config.EMBED_PROVIDER == "hash"


def _content_tokens(text: str) -> set[str]:
    """只取长度 >= 2 的实词（英文单词 / 中文二三四字词），单字和数字不参与判定。"""
    from embeddings import tokenize

    return {t for t in tokenize(text) if len(t) >= 2 and not t.isdigit()}


_IDF_CACHE: dict = {"key": None, "df": None, "n": 0}


def _doc_freq() -> tuple[dict, int]:
    """全库词频，用来判断哪些词有区分度（"公司""流程"这种到处都有的词权重低）。

    离线词面模式下，只有带区分度的词命中才算真命中，这样资料外的问题才会被拒掉。
    """
    st = get_store()
    n = st.count()
    key = (st.name, n)
    if _IDF_CACHE["key"] == key:
        return _IDF_CACHE["df"], _IDF_CACHE["n"]
    df: dict = {}
    for text in st.texts():
        for tok in _content_tokens(text):
            df[tok] = df.get(tok, 0) + 1
    _IDF_CACHE.update({"key": key, "df": df, "n": n})
    return df, n


def _covered(query: str, hits: List[dict]) -> bool:
    """问题里的实词有多少被命中片段真正覆盖。

    只在**库里真实存在的词**上判定：文档用 "battery life"，用户问 "how long does the
    battery last" ——  "last/single" 这类词库里根本没有，拿它们压低覆盖率会把正常问题
    误判成资料外。反过来，问题里的词在库里一个都没有（"capital of France"），
    说明这句问的根本不是这批文档，直接拒答。
    """
    import math

    q_tokens = _content_tokens(query)
    if not q_tokens:
        return True
    blob = " ".join(h["text"] for h in hits)
    hit_tokens = _content_tokens(blob)

    df, n = _doc_freq()
    total = 0.0
    got = 0.0
    for tok in q_tokens:
        d = df.get(tok, 0)
        if d <= 0:  # 库里不存在这个词，不参与本次判定
            continue
        # df 越小权重越高；但设上限，避免几个口语词（"那""具体"）把追问判成资料外
        weight = min(math.log(1.0 + (n / d if d else n + 1)), 4.0)
        total += weight
        if tok in hit_tokens:
            got += weight
    if total <= 0:
        return False  # 问题里的实词在库里一个都没有 → 与这批文档无关
    return (got / total) >= config.LEXICAL_MIN_COVERAGE


def citations(hits: List[dict]) -> List[dict]:
    """去重后的出处清单，按 [1][2] 顺序编号，供界面和回答尾部使用。"""
    seen, out = set(), []
    for h in hits:
        key = (h["source"], h["page"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"n": len(out) + 1, "source": h["source"], "page": h["page"], "score": h["score"]})
    return out


def build_context(hits: List[dict]) -> str:
    """把召回片段拼成带编号的上下文块，编号与 citations 一一对应。"""
    blocks, used = [], {}
    for h in hits:
        key = (h["source"], h["page"])
        if key not in used:
            used[key] = len(used) + 1
        blocks.append(f"[{used[key]}] source={h['source']} page={h['page']}\n{h['text']}")
    return "\n\n---\n\n".join(blocks)
