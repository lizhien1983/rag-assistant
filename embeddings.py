"""向量化层：同一接口三种实现，切换只改 .env，不动业务代码。

- openai : 任意 OpenAI 兼容的 embedding 接口（OpenAI / 方舟 / 硅基流动等）
- local  : chromadb 自带的 ONNX MiniLM，完全离线，首次会下载约 80MB 模型
- hash   : 纯哈希向量，只为「无网络无 Key 时验证链路是否通」而生，不代表语义质量
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import List

import config
from t2s import to_simplified


class BaseEmbedder:
    dim: int = 0

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self) -> None:
        from openai import OpenAI

        if not config.EMBED_API_KEY:
            raise RuntimeError(
                "EMBED_PROVIDER=openai 但没读到 Key。把 OPENAI_API_KEY 写进 .env，"
                "或改用 EMBED_PROVIDER=local（离线免费）。"
            )
        self.client = OpenAI(api_key=config.EMBED_API_KEY, base_url=config.EMBED_BASE_URL,
                             timeout=60, max_retries=3)
        self.model = config.EMBED_MODEL
        self.batch = 64

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.batch):
            batch = [t.replace("\n", " ") for t in texts[i:i + self.batch]]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            out.extend([d.embedding for d in resp.data])
        return out


class LocalEmbedder(BaseEmbedder):
    """chromadb 默认 ONNX 模型，零 API 费用。"""

    def __init__(self) -> None:
        try:
            from chromadb.utils import embedding_functions
        except ImportError as exc:
            raise RuntimeError(
                "EMBED_PROVIDER=local 依赖 chromadb 自带的离线 ONNX 模型，请先 pip install chromadb；"
                "或改用 EMBED_PROVIDER=openai / hash。"
            ) from exc

        self.fn = embedding_functions.DefaultEmbeddingFunction()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [list(map(float, v)) for v in self.fn(texts)]


STOP = set("""a an the of is are was were be been being to in on at for with by as from
and or but if then than that this these those it its they them their there here what
which who whom whose when where why how do does did done has have had will would can
could should may might must not no nor so such very about into over under
的 了 是 在 和 与 也 就 都 而 及 或 吗 呢 吧 啊 之 其 这 那 有 我 你 他 它 們 们 个 個
可以 是否 什么 什麼 哪些 多少 如何 怎么 怎麼 请问 請問""".split())


def tokenize(text: str) -> List[str]:
    """统一的轻量分词，检索与词覆盖判断共用。

    - 繁简先归一，避免「規格」和「规格」被当成两个词；
    - 英文按空格切，相邻两个短词额外拼一份（"micro via" → "microvia"）；
    - 中文没有空格，补二字 / 三字 / 四字切片，单字和长句不参与；
    - 去停用词，并把 "a b c" 这种整句误切出来的长 token 丢掉。
    """
    text = to_simplified((text or "").lower())
    tokens = [t.strip(".,;:()[]\"'?!、，。；：（）【】") for t in text.split()]
    tokens = [t for t in tokens if len(t) > 1 and t not in STOP]

    alpha = [t for t in tokens if t.isalpha()]
    for a, b in zip(alpha, alpha[1:]):
        if len(a) <= 7 and len(b) <= 7:
            tokens.append(a + b)

    tokens = [t for t in tokens if not (re.search(r"[\u4e00-\u9fff]", t) and len(t) > 4)]
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        for n in (2, 3, 4):
            tokens.extend(run[i:i + n] for i in range(len(run) - n + 1))
    return [t for t in tokens if t not in STOP]


class HashEmbedder(BaseEmbedder):
    """确定性哈希向量：相同文本永远得到相同向量，可离线验证「入库→召回→引用」闭环。"""

    dim = 16384

    _tokens = staticmethod(tokenize)

    def _vec(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) % self.dim
            # 带符号哈希：无关词的碰撞正负相消，不会像纯计数那样把相似度虚高
            sign = 1.0 if int(digest[8:10], 16) & 1 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]


def get_embedder() -> BaseEmbedder:
    p = config.EMBED_PROVIDER
    if p == "hash":
        return HashEmbedder()
    if p == "local":
        return LocalEmbedder()
    return OpenAIEmbedder()
