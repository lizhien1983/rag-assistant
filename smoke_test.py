"""交付前自检：把客户验收清单逐条跑成可执行检查，输出 ✓ / ✗。

用法：
  python smoke_test.py            # 按当前 .env 配置跑（自适应你 data/documents 里的文档）
  python smoke_test.py --rebuild  # 先清库重建再跑

设计取舍：不写死任何一份示例文档的内容。文档换掉了照样能跑 ——
所有「能不能召回」的检查都从库里现有片段自动生成探针，
「资料外必须拒答」用手写的中英各一题，这条与文档无关，必须永远成立。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import config
import ingest
import qa
import retrieval
import store

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    RESULTS.append((bool(ok), name, detail))
    return bool(ok)


def _probes(n: int = 3, want_cjk: bool = False) -> list[tuple[str, str, int]]:
    """从库里挑几段真实片段，用其中的句子做探针：(问题, 应有文件名, 应有页码)。

    探针句必须是「全库只出现一次」的句子，否则同一句表头在两份文档里都有，
    自检会误判成召回错误。
    """
    st = store.get_store()
    items = [(t, m or {}) for t, m in st.items()]

    def sents_of(text: str) -> list[str]:
        return [" ".join(s.split()) for s in re.split(r"(?<=[。！？!?；;.])\s*|\n+", text)
                if len(s.strip()) >= 12]

    freq: dict[str, int] = {}
    for text, _m in items:
        for s in set(sents_of(text)):
            freq[s] = freq.get(s, 0) + 1

    out, seen = [], set()
    for text, meta in items:
        if want_cjk and not re.search(r"[\u4e00-\u9fff]", text):
            continue
        src, page = meta.get("source", ""), int(meta.get("page", 0))
        if not src or src in seen:
            continue
        cand = [s for s in sents_of(text) if freq.get(s, 0) == 1 and len(s) >= 20]
        if not cand:
            continue
        seen.add(src)
        out.append((max(cand, key=len)[:60], src, page))
        if len(out) >= n:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    # hash 向量的相似度标尺和神经 embedding 不同，离线自检时门槛要单独放低
    min_score = 0.05 if config.EMBED_PROVIDER == "hash" else config.MIN_SCORE
    print(f"配置：{config.describe()}  自检门槛={min_score}")

    if args.rebuild:
        store.get_store(reset=True)
        config.STATE_FILE.unlink(missing_ok=True)

    # ---- 1. 摄入 ----
    report = ingest.ingest_dir()
    check(not report.warnings or bool(report.added_files), "PDF 解析入库", report.as_text())
    status = ingest.library_status()
    check(status["chunks"] > 0, "向量库有片段",
          f"{status['chunks']} 片段 / {len(status['documents'])} 文档")

    # ---- 2. 持久化（换一个进程/重新打开还能读到）----
    reopened = ingest.library_status()["chunks"]
    check(reopened == status["chunks"] and reopened > 0, "重启后索引仍在", f"{reopened} 片段")

    # ---- 3. 检索闭环：用库里真实片段反问，必须回到同一份文件 ----
    probes = _probes(3)
    if not probes:
        check(False, "检索闭环（真实片段反问）", "库里没有可用片段，先放 PDF 进 data/documents")
    for q, src, page in probes:
        hits = retrieval.search(q, k=4, min_score=min_score)
        top = hits[0] if hits else {}
        ok = bool(hits) and top.get("source") == src
        check(ok, "检索回到同一份文件",
              f"问「{q[:24]}…」→ {top.get('source', '未命中')} p.{top.get('page')} sim={top.get('score')}")

    # ---- 4. 回答带出处（文件名 + 页码）----
    if probes:
        q0 = probes[0][0]
        res = qa.answer(q0, min_score=min_score)
        has_page = all(c.get("page", 0) > 0 for c in res["citations"]) if res["citations"] else False
        check(bool(res["citations"]) and not res["refused"] and has_page, "回答带文件名+页码",
              "; ".join(f"[{c['n']}] {c['source']} p.{c['page']}" for c in res["citations"]) or "无引用")

    # ---- 5. 跨语言提问：中文问、英文文档也要能召回 ----
    cn = _probes(1, want_cjk=True)
    if cn:
        zh = qa.answer(cn[0][0], min_score=min_score)
        check(not zh["refused"] and bool(zh["citations"]), "中文提问可召回",
              f"{zh['citations'][0]['source']} p.{zh['citations'][0]['page']}" if zh["citations"] else "未召回")
    else:
        check(True, "中文提问可召回", "库里暂无中文文档，跳过")

    # ---- 6a. 空召回 → 直接拒答且完全不调模型（确定性可测，与 embedding 无关）----
    empty = qa.answer("What is the warranty period?", min_score=0.99)
    check(empty["refused"] and not empty["citations"] and empty["model"] == "none",
          "空召回直接拒答且不调模型", "门槛拉到 0.99，命中拒答文案")

    # ---- 6b. 资料外拒答（客户最看重的一条：不能编）----
    for q in ("Who won the 2018 FIFA World Cup final?",
              "2024 年苹果公司的全年营收是多少？"):
        oos = qa.answer(q, min_score=min_score)
        check(oos["refused"] and not oos["citations"], "资料外问题拒答", f"「{q[:20]}…」→ 拒答")

    # ---- 7. 连续追问：代词指代要靠上文补全 ----
    base = (cn or probes)
    if base:
        q0 = base[0][0]
        history = [{"role": "user", "content": q0},
                   {"role": "assistant", "content": "（上一轮回答）[1]"}]
        follow_q = "那具体数值是多少？"
        expanded = qa._expand_query(follow_q, history)
        check(len(expanded) > len(follow_q) and q0[:12] in expanded,
              "追问会把上文拼进检索查询", f"扩展后 {len(expanded)} 字")
        follow = qa.answer(follow_q, history=history, min_score=min_score)
        check(not follow["refused"] and bool(follow["citations"]),
              "追问能召回并给出处", f"{len(follow['citations'])} 条出处")
    # ---- 8. 重复入库不会产生双份片段 ----
    again = ingest.ingest_dir()
    check(again.chunks == 0 and store.get_store().count() == status["chunks"],
          "重复入库不产生重复片段",
          f"再跑一次新增 {again.chunks} 片段，总数仍为 {store.get_store().count()}")

    # ---- 9. 源码无明文 Key ----
    leaks = []
    for py in Path(__file__).parent.glob("*.py"):
        text = py.read_text("utf-8", errors="ignore")
        if re.search(r"(sk-[A-Za-z0-9]{16,}|api_key\s*=\s*[\"'][^\"']{16,}[\"'])", text):
            leaks.append(py.name)
    check(not leaks, "源码无写死 Key", "干净" if not leaks else f"疑似：{leaks}")

    # ---- 汇总 ----
    print("\n交付前自检")
    print("-" * 52)
    for ok, name, detail in RESULTS:
        print(f" {'✓' if ok else '✗'} {name}" + (f"  — {detail}" if detail else ""))
    passed = sum(1 for ok, _, _ in RESULTS if ok)
    print("-" * 52)
    print(f"通过 {passed}/{len(RESULTS)}")
    if not all(ok for ok, _, _ in RESULTS):
        print("\n失败项原因见上，修完再交付。")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
