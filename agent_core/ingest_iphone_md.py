"""
把 agent_core/iphone.md 按「## 」小节切成多块，写入项目根目录下的 chroma_db，
与 agent_core.py 里 KBSearchTool 使用同一套向量库与嵌入模型。

用法（在仓库根目录执行）:
    conda activate agent
    python agent_core/ingest_iphone_md.py

默认会优先使用本地目录（不走 Hub）:
    <仓库>/model/all-MiniLM-L6-v2/sentence-transformers/all-MiniLM-L6-v2
    <仓库>/all-MiniLM-L6-v2/sentence-transformers/all-MiniLM-L6-v2
    <仓库>/model/all-MiniLM-L6-v2

可选环境变量:
    IPHONE_MD_PATH        默认: <仓库>/agent_core/iphone.md
    EMBEDDING_MODEL_DIR   显式指定句向量目录（最高优先级）
    EMBEDDING_MODEL_ID    Hub 模型 id，默认 sentence-transformers/all-MiniLM-L6-v2
    HF_ENDPOINT           镜像，国内超时可设: https://hf-mirror.com
    USE_HF_MIRROR=1       自动设置 HF_ENDPOINT 为 hf-mirror（等价于手动 export）
    HF_HUB_DOWNLOAD_TIMEOUT  秒，默认 120
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_local_embedding_dirs(root: Path) -> list[Path]:
    """常见本地下载目录（不访问 Hub）。与 KBSearchTool 顺序一致。"""
    return [
        root / "model" / "all-MiniLM-L6-v2" / "sentence-transformers" / "all-MiniLM-L6-v2",
        root / "all-MiniLM-L6-v2" / "sentence-transformers" / "all-MiniLM-L6-v2",
        root / "model" / "all-MiniLM-L6-v2",
    ]


def _embedding_model_name(root: Path) -> str:
    custom = os.environ.get("EMBEDDING_MODEL_DIR", "").strip()
    if custom and Path(custom).expanduser().is_dir():
        return str(Path(custom).expanduser().resolve())
    for p in _default_local_embedding_dirs(root):
        if p.is_dir():
            return str(p.resolve())
    return os.environ.get(
        "EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
    ).strip()


def split_by_h2(markdown: str) -> list[tuple[str, str]]:
    """
    按以 ## 开头的行切块，返回 [(标题一行, 正文含标题), ...]
    """
    text = markdown.strip("\n")
    # 按行首 ## 切分，保留各块
    parts = re.split(r"(?m)^(?=## )", text)
    out: list[tuple[str, str]] = []
    for raw in parts:
        block = raw.strip()
        if not block:
            continue
        first_line = block.split("\n", 1)[0].strip()
        title = first_line.lstrip("#").strip() if first_line.startswith("#") else first_line[:80]
        out.append((title, block))
    return out


def main() -> None:
    root = _repo_root()
    # 缓解 huggingface.co 连接超时
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    if os.environ.get("USE_HF_MIRROR", "").lower() in ("1", "true", "yes"):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    md_path = Path(os.environ.get("IPHONE_MD_PATH", str(root / "agent_core" / "iphone.md")))
    if not md_path.is_file():
        raise SystemExit(f"找不到文件: {md_path}")

    chroma_dir = root / "chroma_db"
    chroma_dir.mkdir(parents=True, exist_ok=True)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb_name = _embedding_model_name(root)
    print(f"[embed] {emb_name}  device={device}")
    if not Path(emb_name).is_dir() and not os.environ.get("HF_ENDPOINT"):
        print(
            "[提示] 若访问 Hugging Face 超时，可先执行其一再重跑：\n"
            "       export HF_ENDPOINT=https://hf-mirror.com\n"
            "       或  export USE_HF_MIRROR=1\n"
            "       或将已下载模型目录: export EMBEDDING_MODEL_DIR=/你的路径/all-MiniLM-L6-v2"
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=emb_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )

    md = md_path.read_text(encoding="utf-8")
    sections = split_by_h2(md)
    docs = [
        Document(
            page_content=body,
            metadata={"source": "iphone.md", "title": title, "chunk_id": i},
        )
        for i, (title, body) in enumerate(sections)
    ]
    print(f"[chunks] 共 {len(docs)} 块")

    collection = os.environ.get("CHROMA_COLLECTION_NAME", "langchain")
    # 与 KBSearchTool 默认 collection 一致，检索才能命中
    db = Chroma(
        collection_name=collection,
        persist_directory=str(chroma_dir),
        embedding_function=embeddings,
    )
    try:
        db.delete(where={"source": "iphone.md"})
    except Exception as e:
        print(f"[warn] 清理旧 iphone 块（可忽略）: {e}")

    ids = [f"iphone_md_{i}" for i in range(len(docs))]
    db.add_documents(docs, ids=ids)
    print(f"[ok] 已写入 Chroma: {chroma_dir}  collection={collection}")


if __name__ == "__main__":
    main()
