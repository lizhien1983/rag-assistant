"""大模型接入：优先 LangChain 的 ChatOpenAI，导入失败退回 openai SDK 直连。

两者对外都是同一个 .invoke(messages) -> 带 .content 的对象，业务层不用感知区别。
mock 模式不联网，用于无 Key 环境验证链路。
"""
from __future__ import annotations

import re
from typing import List

import config


class MockChat:
    """离线兜底：从召回片段里挑与问题最贴合的原句作答，只为在无 Key 环境验证链路。

    注意这是「摘录」不是「生成」——它只证明检索到的片段里确实有答案、引用页码正确，
    不代表真实模型的组织语言能力。真实 Key 接上后这一段完全不参与。
    """

    model = "mock"

    MAX_CHARS = 360

    def invoke(self, messages):
        class _Msg:
            def __init__(self, content: str) -> None:
                self.content = content

        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        question = user.split("Question:", 1)[-1].strip() if "Question:" in user else ""
        ctx = user.split("Context:", 1)[-1].split("Question:", 1)[0]

        from embeddings import tokenize
        q_tok = {t for t in tokenize(question) if len(t) >= 2}
        q_num = set(re.findall(r"\d+(?:\.\d+)?", question))

        best = []  # (block_no, pos, score, sentence, block_rank)
        for block_rank, block in enumerate(ctx.split("\n\n---\n\n")):
            block = block.strip()
            m = re.match(r"\[(\d+)\]\s+source=.*?page=(\d+)\s*", block, re.S)
            if m:
                no, body = int(m.group(1)), block[m.end():]
            else:
                no, body = 1, block
            for pos, sent in enumerate(re.split(r"(?<=[。！？!?；;])\s*|\n+", body)):
                sent = " ".join(sent.split())
                if len(sent) < 8:
                    continue
                s_tok = {t for t in tokenize(sent) if len(t) >= 2}
                score = len(q_tok & s_tok) / max(1.0, len(s_tok) ** 0.5)
                # 问题里的尺寸/数值出现在句子里，是很强的「就是这句」信号
                if q_num:
                    score += 1.5 * len(q_num & set(re.findall(r"\d+(?:\.\d+)?", sent)))
                if score > 0:
                    best.append((no, pos, score, sent, block_rank))

        if not best:
            return _Msg("(offline extractive mode) 命中了片段，但没有语义模型可组织答案，接上 Key 后由模型作答。 [1]")

        # 只取每一个召回片段里最贴合的那一句，且只看前两个片段：
        # 词面打分分不清「同义词」和「同一个词出现在另一段无关的话里」，放宽到全部片段
        # 就会把保修条款、错误码这种碰巧含同一个词的句子也拼进答案。
        top = max(b[2] for b in best)
        picked, used_blocks = [], set()
        for item in sorted(best, key=lambda x: -x[2]):
            if item[4] > 1 or item[2] < 0.6 * top or item[4] in used_blocks:
                continue
            used_blocks.add(item[4])
            picked.append(item)
            if len(picked) >= 2:
                break
        picked.sort(key=lambda x: (x[0], x[1]))

        out, used = [], []
        for no, _pos, _s, sent, _rank in picked:
            if len(" ".join(out)) + len(sent) > self.MAX_CHARS:
                break
            out.append(sent)
            if no not in used:
                used.append(no)
        tags = "".join(f"[{n}]" for n in used) or "[1]"
        return _Msg(f"(offline extractive mode) {' '.join(out)} {tags}")


class OpenAISDKChat:
    """不依赖 langchain 的等价实现，接口保持一致。"""

    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL,
                             timeout=90, max_retries=2)
        self.model = config.LLM_MODEL

    def invoke(self, messages):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
            temperature=config.LLM_TEMPERATURE,
        )

        class _Msg:
            def __init__(self, content: str) -> None:
                self.content = content

        return _Msg(resp.choices[0].message.content or "")


def get_llm():
    if config.OFFLINE:
        return MockChat()
    if not config.LLM_API_KEY:
        raise RuntimeError("没读到 LLM_API_KEY / OPENAI_API_KEY，请写进 .env，或用 LLM_PROVIDER=mock 离线自检。")

    try:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            timeout=90,
            max_retries=2,
        )
    except Exception:
        print("[llm] LangChain 不可用，改用 openai SDK 直连（等价接口）")
        return OpenAISDKChat()
