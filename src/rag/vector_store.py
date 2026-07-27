"""用于文档嵌入的 ChromaDB 向量存储。"""
import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from .embeddings import get_embeddings

VECTOR_STORE_DIR = os.environ.get("CHROMA_DB_DIR", "./chroma_db")


def get_vector_store() -> Chroma:
    """获取或创建持久化的 ChromaDB 向量存储。

    Returns:
        基于配置的持久化目录的 Chroma 向量存储。
    """
    return Chroma(
        embedding_function=get_embeddings(),
        persist_directory=VECTOR_STORE_DIR,
    )


def add_documents_to_store(
    docs: list[Document], store: Chroma | None = None
) -> Chroma:
    """将文档添加到向量存储并在插入后持久化。

    Args:
        docs: 需要嵌入和存储的文档列表。
        store: 已有的 Chroma 实例，为 None 则创建新的。

    Returns:
        已添加文档的 Chroma 向量存储。
    """
    if store is None:
        store = get_vector_store()
    if docs:
        store.add_documents(docs)
    return store
