"""界面文案。默认英文（交付给海外客户），UI_LANG=zh 切中文。"""
from __future__ import annotations

import config

TEXTS = {
    "en": {
        "title": "RAG Document Assistant",
        "caption": "Retrieve first, answer second. Answers come only from your documents, cited by file and page.",
        "kb": "Knowledge base",
        "metric_chunks": "Indexed chunks",
        "doc_stats": "{docs} documents / {pages} pages",
        "doc_list": "Documents",
        "upload": "Upload PDFs",
        "upload_hint": "Multiple files allowed. Text-based PDFs only (no OCR yet).",
        "ingest": "Index",
        "reindex": "Rebuild",
        "ingesting": "Extracting, chunking, embedding…",
        "ingest_ok": "Ingested",
        "ingest_fail": "Ingestion failed: {err}",
        "rebuilt": "Index cleared. Upload your PDFs and hit Index again.",
        "already_empty": "The index is already empty.",
        "retrieval": "Retrieval",
        "topk": "Top-K",
        "min_score": "Similarity floor",
        "min_score_help": "Chunks below the floor are dropped. If everything is dropped, the model is not called at all — the app refuses instead.",
        "runtime": "Runtime config",
        "offline_warn": "Offline self-test mode (mock + hash). Answers are extractive only — not the real model.",
        "clear_chat": "Clear conversation",
        "empty_state": "Upload PDFs on the left and click Index, then ask away.",
        "try_asking": "Try one of these",
        "placeholder": "Ask something about these documents…",
        "sources": "Sources ({n})",
        "source_line": "**[{n}]** `{source}` · page **{page}** · similarity {score}",
        "refused_note": "Refused: this is genuinely not in the documents, and the model was not asked to guess.",
        "chunks": "Retrieved chunks",
        "meta": "model {model} · {elapsed}s",
        "retrieving": "Searching…",
        "call_fail": "Request failed: {err}",
        "page": "page",
    },
    "zh": {
        "title": "RAG 文档问答助手",
        "caption": "先检索、再作答；回答只来自你上传的文档，并标注文件名与页码。",
        "kb": "知识库",
        "metric_chunks": "已入库片段",
        "doc_stats": "文档 {docs} 份 / 共 {pages} 页",
        "doc_list": "文档清单",
        "upload": "上传 PDF",
        "upload_hint": "支持多选，文字版 PDF（扇描件暂不支持）",
        "ingest": "入库",
        "reindex": "重建索引",
        "ingesting": "解析 / 切分 / 向量化中…",
        "ingest_ok": "入库结果",
        "ingest_fail": "入库失败：{err}",
        "rebuilt": "索引已清空，请重新点「入库」。",
        "already_empty": "索引本来就是空的。",
        "retrieval": "检索参数",
        "topk": "Top-K",
        "min_score": "相似度门槛",
        "min_score_help": "低于门槛的片段直接丢弃；全丢弃则不调用模型、直接拒答",
        "runtime": "运行配置",
        "offline_warn": "当前是离线自检模式（mock + hash），回答只做摘录，不代表真实模型效果。",
        "clear_chat": "清空对话",
        "empty_state": "上传 PDF 并点「入库」，然后就可以提问了。",
        "try_asking": "可以试试这些问题",
        "placeholder": "就这些文档提个问题…",
        "sources": "出处 {n} 条",
        "source_line": "**[{n}]** `{source}` · 第 **{page}** 页 · 相似度 {score}",
        "refused_note": "已拒答：资料中确实没有相关内容，模型没有被要求硬答。",
        "chunks": "召回片段原文",
        "meta": "模型 {model} · 耗时 {elapsed}s",
        "retrieving": "检索中…",
        "call_fail": "调用失败：{err}",
        "page": "页",
    },
}

LANG = config.UI_LANG if config.UI_LANG in TEXTS else "en"


def t(key: str, **kwargs) -> str:
    text = TEXTS[LANG].get(key) or TEXTS["en"].get(key) or key
    return text.format(**kwargs) if kwargs else text
