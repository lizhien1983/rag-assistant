"""集中配置。所有可调参数走环境变量，真实 Key 只放 .env，源码里不留明文。"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ---------- 路径 ----------
DATA_DIR = ROOT / "data"
DOC_DIR = Path(os.getenv("DOC_DIR") or (DATA_DIR / "documents"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR") or (DATA_DIR / "chroma_db"))
FAISS_DIR = Path(os.getenv("FAISS_DIR") or (DATA_DIR / "faiss_db"))
NUMPY_DIR = Path(os.getenv("NUMPY_DIR") or (DATA_DIR / "numpy_db"))
# 登记表跟着向量库目录走：只要指定了 NUMPY_DIR/FAISS_DIR/CHROMA_DIR 之一，
# 登记表就落在同级的 data 根下，避免「库被清空、登记表还认为已入库」导致全量跳过
_DATA_BASE = Path(os.getenv("DATA_BASE") or
                  (Path(os.getenv("FAISS_DIR") or os.getenv("NUMPY_DIR") or os.getenv("CHROMA_DIR")).parent
                   if (os.getenv("FAISS_DIR") or os.getenv("NUMPY_DIR") or os.getenv("CHROMA_DIR"))
                   else DATA_DIR))
# 入库登记表：默认跟向量库同目录，换库目录时一起走，否则会出现「库空了但登记表还记着」
STATE_FILE = Path(os.getenv("STATE_FILE") or (_DATA_BASE / "ingest_state.json"))
COLLECTION = os.getenv("COLLECTION", "docs")
# auto：优先 FAISS，被系统策略拦/未装则自动退回纯 numpy；也可写死 faiss | numpy | chroma
VECTOR_STORE = os.getenv("VECTOR_STORE", "auto").lower()

DOC_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
FAISS_DIR.mkdir(parents=True, exist_ok=True)
NUMPY_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 切分 / 检索 ----------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "4"))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "6"))

# 界面语言：en（交付海外客户默认）/ zh
UI_LANG = os.getenv("UI_LANG", "en").lower()

# PDF 解析后端：auto（pypdf 优先，取不到字再退 pdfplumber）/ pypdf / pdfplumber
PDF_BACKEND = os.getenv("PDF_BACKEND", "auto").lower()
# 单个文件最多解析多少页，0 = 不限（防止超大文件卡住界面）
MAX_PAGES = int(os.getenv("MAX_PAGES", "0"))

# 词覆盖闸：召回到的片段里，问题中的实词占比低于此值就判为不相关、直接拒答。
# auto = 只在离线词面模式（hash）开启；真实 embedding 靠语义即可，不需要。
LEXICAL_GATE = os.getenv("LEXICAL_GATE", "auto").lower()
LEXICAL_MIN_COVERAGE = float(os.getenv("LEXICAL_MIN_COVERAGE", "0.25"))

# ---------- 服务商预设 ----------
# 只要目标是 OpenAI 兼容接口，改 base_url + model 名即可互换，代码不用动
PRESETS = {
    "openai": {
        "base_url": None,
        "chat_model": "gpt-4o-mini",
        "embed_model": "text-embedding-3-small",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "chat_model": "deepseek-chat",
        "embed_model": None,  # 无 embedding 接口，走 local
    },
    "ark": {  # 火山方舟，模型 ID 形如 ep-2024xxxx 或 doubao-xxx
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "chat_model": "doubao-seed-1-6",
        "embed_model": "doubao-embedding-large-text-250515",
    },
    "mock": {"base_url": None, "chat_model": "mock", "embed_model": None},
}

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", LLM_PROVIDER).lower()
_preset = PRESETS.get(LLM_PROVIDER, PRESETS["openai"])

LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or _preset["base_url"]
LLM_MODEL = os.getenv("LLM_MODEL") or _preset["chat_model"]
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))

_e_preset = PRESETS.get(EMBED_PROVIDER, _preset)
EMBED_API_KEY = os.getenv("EMBED_API_KEY") or LLM_API_KEY
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL") or _e_preset["base_url"]
EMBED_MODEL = os.getenv("EMBED_MODEL") or _e_preset["embed_model"] or "text-embedding-3-small"

# 离线自检模式：LLM_PROVIDER=mock + EMBED_PROVIDER=hash，无需任何 Key 即可跑通全链路
OFFLINE = LLM_PROVIDER == "mock"

# 余弦相似度下限：低于此值的召回片段一律丢弃，全丢弃时不调模型、直接拒答。
# hash 向量是词面匹配，相似度标尺比真实 embedding 低一大截，默认门槛同步下调。
_DEFAULT_MIN_SCORE = "0.05" if EMBED_PROVIDER == "hash" else "0.20"
MIN_SCORE = float(os.getenv("MIN_SCORE") or _DEFAULT_MIN_SCORE)


def describe() -> dict:
    """给界面和日志用的一行摘要，不含 Key。"""
    return {
        "llm": f"{LLM_PROVIDER}/{LLM_MODEL}",
        "embed": f"{EMBED_PROVIDER}/{EMBED_MODEL}",
        "store": VECTOR_STORE,
        "key_loaded": bool(LLM_API_KEY),
        "chunk": f"{CHUNK_SIZE}/{CHUNK_OVERLAP}",
        "top_k": TOP_K,
        "min_score": MIN_SCORE,
    }
