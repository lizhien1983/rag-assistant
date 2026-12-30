"""向量库适配层：numpy / FAISS / ChromaDB 走同一组接口，换后端只改 .env。

默认 auto：先试 FAISS，导入失败（例如 Windows 应用控制策略拦截未签名 DLL）
自动退回纯 numpy 实现。原型规模（几万片段以内）numpy 暴力余弦足够快，
而且零原生依赖 —— 公司电脑上也不会因为 DLL 策略直接跑不起来。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import config


class BaseStore:
    name = "base"

    def add(self, ids: List[str], texts: List[str], metadatas: List[dict],
            vectors: List[List[float]]) -> None: ...
    def query(self, vector: List[float], k: int,
              source_filter: Optional[str] = None) -> List[Tuple[str, dict, float]]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...
    def sources(self) -> List[str]: ...
    def items(self) -> List[Tuple[str, dict]]:
        return []

    def texts(self) -> List[str]:
        return [t for t, _ in self.items()]


def _l2norm(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class NumpyStore(BaseStore):
    """纯 numpy 余弦检索，落盘为 .npz + JSON，无任何原生扩展依赖。"""

    name = "numpy"

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = Path(folder or config.NUMPY_DIR)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.vec_path = self.folder / "vectors.npz"
        self.meta_path = self.folder / "meta.json"
        self.rows: List[dict] = json.loads(self.meta_path.read_text("utf-8")) if self.meta_path.exists() else []
        if self.vec_path.exists():
            self.matrix = np.load(self.vec_path)["v"].astype("float32")
        else:
            self.matrix = np.zeros((0, 0), dtype="float32")

    def add(self, ids, texts, metadatas, vectors) -> None:
        if not texts:
            return
        existing = {r["id"] for r in self.rows}
        keep = [i for i, _id in enumerate(ids) if _id not in existing]
        if not keep:
            return  # 全部已入库，避免重复片段
        ids = [ids[i] for i in keep]
        texts = [texts[i] for i in keep]
        metadatas = [metadatas[i] for i in keep]
        vectors = [vectors[i] for i in keep]
        mat = _l2norm(np.asarray(vectors, dtype="float32"))
        if self.matrix.size == 0:
            self.matrix = mat
        else:
            if self.matrix.shape[1] != mat.shape[1]:
                raise RuntimeError(
                    f"索引维度是 {self.matrix.shape[1]}，新向量是 {mat.shape[1]}，"
                    "说明换了 embedding 模型。请先重建索引。"
                )
            self.matrix = np.vstack([self.matrix, mat])
        for i, text, meta in zip(ids, texts, metadatas):
            self.rows.append({"id": i, "text": text, "meta": meta})
        self._flush()

    def _flush(self) -> None:
        np.savez_compressed(self.vec_path, v=self.matrix)
        self.meta_path.write_text(json.dumps(self.rows, ensure_ascii=False), "utf-8")

    def items(self) -> List[Tuple[str, dict]]:
        return [(r.get("text", ""), r.get("meta", {})) for r in self.rows]

    def query(self, vector, k, source_filter=None):
        if self.matrix.size == 0 or not self.rows:
            return []
        q = _l2norm(np.asarray([vector], dtype="float32"))[0]
        scores = self.matrix @ q  # 已归一化，内积即余弦
        order = np.argsort(-scores)
        out: List[Tuple[str, dict, float]] = []
        for idx in order:
            row = self.rows[int(idx)]
            meta = row["meta"]
            if source_filter and meta.get("source") != source_filter:
                continue
            out.append((row["text"], meta, 1.0 - float(scores[int(idx)])))
            if len(out) >= k:
                break
        return out

    def count(self) -> int:
        return len(self.rows)

    def reset(self) -> None:
        for p in (self.vec_path, self.meta_path):
            if p.exists():
                p.unlink()
        self.rows = []
        self.matrix = np.zeros((0, 0), dtype="float32")

    def sources(self) -> List[str]:
        return sorted({r["meta"].get("source", "") for r in self.rows if r["meta"].get("source")})


class FaissStore(BaseStore):
    name = "faiss"

    def __init__(self, folder: Path | None = None) -> None:
        import faiss

        self.faiss = faiss
        self.folder = Path(folder or config.FAISS_DIR)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / "index.faiss"
        self.meta_path = self.folder / "meta.json"
        self.rows: List[dict] = json.loads(self.meta_path.read_text("utf-8")) if self.meta_path.exists() else []
        self.index = faiss.read_index(str(self.index_path)) if self.index_path.exists() else None
        self._dim = self.index.d if self.index is not None else None

    def _ensure(self, dim: int):
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(dim)  # 内积 + 已归一化 = 余弦相似度
            self._dim = dim
        elif self._dim != dim:
            raise RuntimeError(
                f"索引维度是 {self._dim}，新向量是 {dim}，说明换了 embedding 模型。请先重建索引。"
            )
        return self.index

    def add(self, ids, texts, metadatas, vectors) -> None:
        if not texts:
            return
        existing = {r["id"] for r in self.rows}
        keep = [i for i, _id in enumerate(ids) if _id not in existing]
        if not keep:
            return
        ids = [ids[i] for i in keep]
        texts = [texts[i] for i in keep]
        metadatas = [metadatas[i] for i in keep]
        vectors = [vectors[i] for i in keep]
        mat = _l2norm(np.asarray(vectors, dtype="float32"))
        index = self._ensure(mat.shape[1])
        index.add(mat)
        for i, text, meta in zip(ids, texts, metadatas):
            self.rows.append({"id": i, "text": text, "meta": meta})
        self._flush()

    def _flush(self) -> None:
        self.faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self.rows, ensure_ascii=False), "utf-8")

    def query(self, vector, k, source_filter=None):
        if self.index is None or not self.rows:
            return []
        q = _l2norm(np.asarray([vector], dtype="float32"))
        n = len(self.rows) if not source_filter else min(len(self.rows), k * 20)
        scores, idx = self.index.search(q, min(n, len(self.rows)))
        out: List[Tuple[str, dict, float]] = []
        for score, row_id in zip(scores[0], idx[0]):
            if row_id < 0:
                continue
            row = self.rows[int(row_id)]
            meta = row["meta"]
            if source_filter and meta.get("source") != source_filter:
                continue
            out.append((row["text"], meta, 1.0 - float(score)))  # 转成距离，和 chroma 语义一致
        return out

    def count(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def reset(self) -> None:
        if self.index_path.exists():
            self.index_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()
        self.rows = []
        self.index = None

    def sources(self) -> List[str]:
        return sorted({r["meta"].get("source", "") for r in self.rows if r["meta"].get("source")})

    def items(self) -> List[Tuple[str, dict]]:
        return [(r.get("text", ""), r.get("meta", {})) for r in self.rows]


class ChromaStore(BaseStore):
    name = "chroma"

    def __init__(self, reset: bool = False) -> None:
        import chromadb

        self.client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        if reset:
            try:
                self.client.delete_collection(config.COLLECTION)
            except Exception:
                pass
        self.col = self._open()

    def _open(self):
        return self.client.get_or_create_collection(
            name=config.COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, ids, texts, metadatas, vectors) -> None:
        if not texts:
            return
        for i in range(0, len(texts), 128):
            self.col.add(ids=ids[i:i + 128], documents=texts[i:i + 128],
                         embeddings=vectors[i:i + 128], metadatas=metadatas[i:i + 128])

    def query(self, vector, k, source_filter=None):
        if self.count() == 0:
            return []
        where = {"source": source_filter} if source_filter else None
        res = self.col.query(query_embeddings=[vector], n_results=min(k, self.count()),
                             where=where, include=["documents", "metadatas", "distances"])
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [(d, m or {}, float(dist)) for d, m, dist in zip(docs, metas, dists)]

    def count(self) -> int:
        return self.col.count()

    def reset(self) -> None:
        try:
            self.client.delete_collection(config.COLLECTION)
        except Exception:
            pass
        self.col = self._open()

    def sources(self) -> List[str]:
        if self.count() == 0:
            return []
        got = self.col.get(include=["metadatas"])
        return sorted({m.get("source", "") for m in got["metadatas"] if m})

    def items(self) -> List[Tuple[str, dict]]:
        if self.count() == 0:
            return []
        got = self.col.get(include=["documents", "metadatas"])
        return list(zip(got["documents"], got["metadatas"]))


_STORE: Optional[BaseStore] = None


def _build() -> BaseStore:
    want = config.VECTOR_STORE
    if want == "chroma":
        return ChromaStore()
    if want == "numpy":
        return NumpyStore()
    if want == "faiss":
        return FaissStore()
    try:
        return FaissStore()
    except Exception as exc:
        print(f"[store] FAISS 不可用（{type(exc).__name__}），自动切换纯 numpy 检索")
        return NumpyStore()


def get_store(reset: bool = False) -> BaseStore:
    """进程内复用同一个实例，避免 Streamlit 每次交互都重建索引。"""
    global _STORE
    if _STORE is None:
        _STORE = _build()
    if reset:
        _STORE.reset()
    return _STORE


def backend_name() -> str:
    return get_store().name
