"""文档摄入：PDF → 逐页文本（保留页码）→ 切分 → 向量化 → 本地向量库持久化。

关键点：页码在切分前就写进 metadata，切完每个 chunk 都带着 (文件, 页码)，
这样回答才有出处可查；这也是客户验收里最容易翻车的一环。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import pdftext

import config
import splitter as text_splitter


@dataclass
class IngestReport:
    added_files: List[str] = field(default_factory=list)
    skipped_files: List[str] = field(default_factory=list)
    chunks: int = 0
    empty_pages: int = 0
    warnings: List[str] = field(default_factory=list)

    def as_text(self) -> str:
        parts = [f"新增 {len(self.added_files)} 个文件 / {self.chunks} 个片段"]
        if self.skipped_files:
            parts.append(f"已入库跳过 {len(self.skipped_files)} 个")
        if self.empty_pages:
            parts.append(f"空页 {self.empty_pages} 页（疑似扫描件）")
        if self.warnings:
            parts.extend(self.warnings)
        return "；".join(parts)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pages(pdf_path: Path) -> tuple[List[tuple[int, str]], int]:
    """返回 [(页码, 正文)]，页码从 1 开始；第二个返回值是空页数量。"""
    pages, empty, _warn = pdftext.load_pages(Path(pdf_path))
    return pages, empty


def split_pages(pages: List[tuple[int, str]], source: str) -> tuple[List[str], List[dict]]:
    texts: List[str] = []
    metas: List[dict] = []
    for page_no, page_text in pages:
        for idx, chunk in enumerate(text_splitter.split_text(page_text)):
            chunk = chunk.strip()
            if len(chunk) < 20:  # 页眉页脚残片，丢掉
                continue
            texts.append(chunk)
            metas.append({"source": source, "page": page_no, "chunk": idx})
    return texts, metas


def _load_state() -> Dict[str, dict]:
    if config.STATE_FILE.exists():
        try:
            return json.loads(config.STATE_FILE.read_text("utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_state(state: Dict[str, dict]) -> None:
    config.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), "utf-8")


def get_store(reset: bool = False):
    """兼容旧调用名，实际走 store 适配层。"""
    import store as _store
    return _store.get_store(reset=reset)


def _library_drift(st, state: Dict[str, dict]) -> int:
    """库里片段数 − 登记表里的片段数。

    大于 0：库里有「登记表不认识」的残留片段（换过 embedding、换过切分参数、
    或者手动删了登记表却没清库），再入库就会出现同一段文字两份引用。
    小于 0：库被清空/换盘了，登记表却还认为已入库，会导致全部文件被跳过、查到空结果。
    两个方向都算不一致，都要重建。
    """
    expected = sum(v.get("chunks", 0) for k, v in state.items()
                   if isinstance(v, dict) and not k.startswith("__"))
    return int(st.count()) - expected


def ingest_files(paths: List[Path], force: bool = False, embedder=None) -> IngestReport:
    from embeddings import get_embedder

    embedder = embedder or get_embedder()
    st = get_store()
    state = _load_state()
    report = IngestReport()

    sig = f"{config.EMBED_PROVIDER}:{config.EMBED_MODEL}"
    if state.get("__embedder__") and state["__embedder__"] != sig and st.count() > 0:
        raise RuntimeError(
            f"当前向量库是用 {state['__embedder__']} 建的，和现在的 {sig} 不一致，"
            "维度对不上会报错。请先 reset 重建索引。"
        )

    drift = _library_drift(st, state)
    if not force and drift != 0:
        # 库和登记表对不上 → 清库 + 清登记表全量重建，宁可多花几秒也不要留重复片段或空库
        st.reset()
        state = {k: v for k, v in state.items() if k.startswith("__")}
        if drift > 0:
            report.warnings.append(f"发现 {drift} 个无主片段，已清库重建")
        else:
            report.warnings.append(f"向量库比登记表少 {abs(drift)} 个片段（库被清过），已全量重建")

    # 登记表里有、目录里已经删掉的文件：它的片段还留在库里，回答可能引用一份已经不存在的文档
    present = {Path(p).name for p in paths}
    gone = [k for k in state if not k.startswith("__") and k not in present]
    if gone and not force:
        st.reset()
        state = {k: v for k, v in state.items() if k.startswith("__")}
        report.warnings.append(f"文件已删除（{', '.join(gone[:3])}…），已清库重建")
    state["__embedder__"] = sig

    for path in paths:
        path = Path(path)
        digest = file_sha256(path)
        if not force and state.get(path.name, {}).get("sha") == digest:
            report.skipped_files.append(path.name)
            continue

        try:
            pages, empty = load_pages(path)
        except Exception as exc:  # 加密/损坏的 PDF
            report.warnings.append(f"{path.name} 解析失败：{exc}")
            continue
        report.empty_pages += empty
        if not pages:
            report.warnings.append(f"{path.name} 提取不到文字，疑似扫描件（本原型不含 OCR）")
            continue

        texts, metas = split_pages(pages, path.name)
        if not texts:
            report.warnings.append(f"{path.name} 正文过短，未生成片段")
            continue

        vectors = embedder.embed_documents(texts)
        ids = [f"{digest[:10]}-{i}" for i in range(len(texts))]
        for i in range(0, len(texts), 128):
            st.add(
                ids=ids[i:i + 128],
                texts=texts[i:i + 128],
                vectors=vectors[i:i + 128],
                metadatas=metas[i:i + 128],
            )
        state[path.name] = {"sha": digest, "chunks": len(texts), "pages": len(pages)}
        report.added_files.append(path.name)
        report.chunks += len(texts)

    _save_state(state)
    return report


def ingest_dir(folder: Path | None = None, force: bool = False) -> IngestReport:
    folder = Path(folder or config.DOC_DIR)
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        return IngestReport(warnings=[f"{folder} 里没有 PDF"])
    return ingest_files(pdfs, force=force)


def library_status() -> dict:
    st = get_store()
    state = {k: v for k, v in _load_state().items() if isinstance(v, dict)}
    return {
        "chunks": st.count(),
        "documents": sorted(state.keys()),
        "pages": sum(v.get("pages", 0) for v in state.values()),
    }
