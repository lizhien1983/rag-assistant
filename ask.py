"""命令行入口：先在终端把「检索 → 作答 → 出处」跑通，界面只是最后一层壳。

用法：
  python ask.py "How long is the warranty?"
  python ask.py --chat            # 进入连续追问模式，验证对话历史
"""
from __future__ import annotations

import argparse

import config
import qa


def _show(res: dict) -> None:
    print("\n" + res["answer"])
    if res["citations"]:
        print(qa.format_citations(res["citations"]))
    print(f"\n[模型 {res['model']} · 耗时 {res['elapsed']}s · 拒答={res['refused']}]")


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG 文档问答 · 命令行版")
    ap.add_argument("question", nargs="?", help="要问的问题")
    ap.add_argument("-k", "--top-k", type=int, default=None)
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--chat", action="store_true", help="连续追问模式（带对话历史）")
    args = ap.parse_args()

    print(f"配置：{config.describe()}")
    if config.OFFLINE:
        print("⚠ 离线自检模式：回答只做摘录，接上 Key 才有真实模型效果。")

    if args.chat:
        history: list[dict] = []
        print("输入问题，回车发送；exit 退出。")
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("exit", "quit", ""):
                break
            res = qa.answer(q, history=history, k=args.top_k, min_score=args.min_score)
            _show(res)
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": res["answer"]})
        return

    if not args.question:
        ap.error("请给出问题，或用 --chat")
    _show(qa.answer(args.question, k=args.top_k, min_score=args.min_score))


if __name__ == "__main__":
    main()
