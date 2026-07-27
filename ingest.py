"""文档导入脚本：加载 docs/ 目录中的文档 → 分块 → 向量化入库 → 构建 BM25 索引。"""
import os
import sys
import pickle
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.logger import setup_logging, get_logger
from src.rag.loader import load_documents
from src.rag.splitter import get_splitter
from src.rag.vector_store import get_vector_store, add_documents_to_store
from src.rag.bm25 import BM25Manager

setup_logging()
logger = get_logger("ingest")

CHROMA_DB_DIR = os.environ.get("CHROMA_DB_DIR", "./chroma_db")
BM25_INDEX_PATH = os.path.join(CHROMA_DB_DIR, "bm25_index.pkl")


def main(docs_dir: str = "docs"):
    """完整的数据导入流程。"""
    # 1. 加载文档
    logger.info("正在加载文档: %s ...", docs_dir)
    raw_docs = load_documents(docs_dir)

    if not raw_docs:
        logger.warning("未找到任何文档！请将 MD/PDF/DOCX 文件放入 %s/ 目录。", docs_dir)
        return

    logger.info("已加载 %d 个文档", len(raw_docs))

    # 2. 文本分块
    splitter = get_splitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(raw_docs)
    logger.info("已分块为 %d 个片段 (chunk_size=400, overlap=50)", len(chunks))

    # 3. 向量化并存入 ChromaDB
    logger.info("正在向量化并存入 ChromaDB (%s) ...", CHROMA_DB_DIR)
    store = get_vector_store()
    add_documents_to_store(chunks, store)
    logger.info("ChromaDB 入库完成")

    # 4. 构建并保存 BM25 索引
    logger.info("正在构建 BM25 关键词索引 ...")
    bm25 = BM25Manager(chunks)
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25.to_dict(), f)
    logger.info("BM25 索引已保存到 %s (%d 条文档)", BM25_INDEX_PATH, len(chunks))

    logger.info("导入完成！共 %d 个文档 → %d 个片段", len(raw_docs), len(chunks))


if __name__ == "__main__":
    docs_dir = sys.argv[1] if len(sys.argv) > 1 else "docs"
    main(docs_dir)
