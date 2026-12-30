"""PDF 取文本：默认 pypdf（快一个数量级），取不到字再退回 pdfplumber。

实测同一批工作文档：pypdf 三份共 10s；pdfplumber 在某份 21 页图纸型 PDF 上
会长时间卡住（版面分析开销大）。所以默认 pypdf，pdfplumber 只做兜底。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import config


def _pypdf(path: Path, max_pages: int) -> List[Tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: List[Tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        if max_pages and i > max_pages:
            break
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        pages.append((i, text))
    return pages


def _pdfplumber(path: Path, max_pages: int) -> List[Tuple[int, str]]:
    import pdfplumber

    pages: List[Tuple[int, str]] = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            if max_pages and i > max_pages:
                break
            try:
                text = (page.extract_text() or "").strip()
            except Exception:
                text = ""
            pages.append((i, text))
    return pages


def load_pages(path: Path, max_pages: int | None = None) -> Tuple[List[Tuple[int, str]], int, list[str]]:
    """返回 ([(页码, 正文)], 空页数, 警告列表)。页码从 1 开始。"""
    max_pages = config.MAX_PAGES if max_pages is None else max_pages
    warnings: list[str] = []
    backend = config.PDF_BACKEND
    raw: List[Tuple[int, str]] = []

    if backend in ("auto", "pypdf"):
        try:
            raw = _pypdf(Path(path), max_pages)
        except Exception as exc:
            warnings.append(f"{Path(path).name} pypdf 解析失败（{type(exc).__name__}），改用 pdfplumber")

    if not raw or (backend in ("auto",) and sum(len(t) for _, t in raw) < 50):
        if backend in ("auto",):
            try:
                alt = _pdfplumber(Path(path), max_pages)
                if sum(len(t) for _, t in alt) > sum(len(t) for _, t in raw):
                    raw = alt
                    warnings.append(f"{Path(path).name} 已用 pdfplumber 兜底解析")
            except Exception as exc:
                warnings.append(f"{Path(path).name} pdfplumber 兜底失败（{type(exc).__name__}）")
        elif backend == "pdfplumber":
            raw = _pdfplumber(Path(path), max_pages)

    pages = [(n, t) for n, t in raw if t]
    empty = sum(1 for _, t in raw if not t)
    return pages, empty, warnings
