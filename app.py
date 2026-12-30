"""Streamlit 前端：上传 → 入库 → 提问 → 看回答与出处。

界面刻意做成三块（上传区 / 对话区 / 出处区），不做多余美化 —— 原型阶段
客户要看的是「流程真的走通了」，不是皮肤。文案默认英文，UI_LANG=zh 切中文。
"""
from __future__ import annotations

import streamlit as st

import config
import ingest
import qa
import store
from ui import t

st.set_page_config(page_title="RAG Assistant", page_icon="📚", layout="wide")

EXAMPLES_EN = [
    "How long does the battery last on a single charge?",
    "How often should the air filter be replaced?",
    "What does error E-204 mean and how do I fix it?",
]
EXAMPLES_ZH = [
    "这台设备的保修期是多久？",
    "空气滤芯多久换一次？",
    "E-204 报错是什么意思，怎么修？",
]


@st.cache_data(ttl=3, show_spinner=False)
def _status() -> dict:
    return ingest.library_status()


def _embedder():
    if "embedder" not in st.session_state:
        from embeddings import get_embedder
        st.session_state["embedder"] = get_embedder()
    return st.session_state["embedder"]


def _sidebar() -> None:
    with st.sidebar:
        st.subheader(t("kb"))
        info = _status()
        st.metric(t("metric_chunks"), info["chunks"])
        st.caption(t("doc_stats", docs=len(info["documents"]), pages=info["pages"]))
        if info["documents"]:
            with st.expander(t("doc_list")):
                for name in info["documents"]:
                    st.write(f"· {name}")

        st.divider()
        st.subheader(t("upload"))
        files = st.file_uploader(t("upload_hint"), type=["pdf"], accept_multiple_files=True)

        col1, col2 = st.columns(2)
        if col1.button(t("ingest"), type="primary", use_container_width=True, disabled=not files):
            saved = []
            for f in files:
                target = config.DOC_DIR / f.name
                target.write_bytes(f.getbuffer())
                saved.append(target)
            with st.spinner(t("ingesting")):
                try:
                    report = ingest.ingest_files(saved, embedder=_embedder())
                except Exception as exc:
                    st.error(t("ingest_fail", err=exc))
                else:
                    st.success(f"{t('ingest_ok')} — {report.as_text()}")
                    for w in report.warnings:
                        st.warning(w)
                    _status.clear()

        if col2.button(t("reindex"), use_container_width=True):
            if info["chunks"]:
                store.get_store(reset=True)
                config.STATE_FILE.unlink(missing_ok=True)
                st.session_state.pop("embedder", None)
                _status.clear()
                st.warning(t("rebuilt"))
            else:
                st.info(t("already_empty"))

        st.divider()
        st.subheader(t("retrieval"))
        st.session_state["top_k"] = st.slider(t("topk"), 1, 10, config.TOP_K)
        st.session_state["min_score"] = st.slider(t("min_score"), 0.0, 0.9,
                                                  round(config.MIN_SCORE, 2), 0.05,
                                                  help=t("min_score_help"))

        with st.expander(t("runtime")):
            for key, value in config.describe().items():
                st.write(f"`{key}` = {value}")
            if config.OFFLINE:
                st.warning(t("offline_warn"))

        if st.button(t("clear_chat"), use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()


def _render_answer(res: dict) -> None:
    st.markdown(res["answer"])
    if res["refused"]:
        st.info(t("refused_note"))
        return
    if res["citations"]:
        with st.expander(t("sources", n=len(res["citations"])), expanded=True):
            for c in res["citations"]:
                st.markdown(t("source_line", n=c["n"], source=c["source"],
                              page=c["page"], score=c["score"]))
    if res["hits"]:
        with st.expander(t("chunks")):
            for i, h in enumerate(res["hits"], 1):
                st.caption(f"{i}. {h['source']} p.{h['page']} · sim {h['score']}")
                st.code(h["text"], language="text")
    st.caption(t("meta", model=res["model"], elapsed=res["elapsed"]))


def main() -> None:
    _sidebar()

    st.title(t("title"))
    st.caption(t("caption"))

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    info = _status()
    if info["chunks"] == 0:
        st.info(t("empty_state"))
        with st.expander(t("try_asking")):
            for q in (EXAMPLES_ZH if t("page") == "页" else EXAMPLES_EN):
                st.write(f"· {q}")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("result"):
                _render_answer(msg["result"])
            else:
                st.markdown(msg["content"])

    question = st.chat_input(t("placeholder"))
    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    history = [m for m in st.session_state["messages"][:-1] if m["role"] in ("user", "assistant")]
    with st.chat_message("assistant"):
        with st.spinner(t("retrieving")):
            try:
                res = qa.answer(question, history=history,
                                k=st.session_state.get("top_k", config.TOP_K),
                                min_score=st.session_state.get("min_score", config.MIN_SCORE),
                                embedder=_embedder())
            except Exception as exc:
                st.error(t("call_fail", err=exc))
                return
        _render_answer(res)

    st.session_state["messages"].append({"role": "assistant", "content": res["answer"], "result": res})


if __name__ == "__main__":
    main()
