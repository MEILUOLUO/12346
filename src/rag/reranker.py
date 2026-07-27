"""基于 Ollama bge-reranker-v2-m3 的 Cross-Encoder 重排序器。"""
import os
import logging
import requests
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
RERANKER_MODEL = "bge-reranker-v2-m3"


def rerank(query: str, docs: list[Document], top_n: int = 3) -> list[Document]:
    """使用 Ollama /api/rerank 批量接口对文档重新排序。

    Args:
        query: 用户的问题。
        docs: 待重排序的候选文档列表。
        top_n: 重排序后返回的文档数量。

    Returns:
        重排序后的文档列表，最佳匹配在前，数量不超过 top_n。
    """
    if not docs:
        return []

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/rerank",
            json={
                "model": RERANKER_MODEL,
                "query": query,
                "documents": [d.page_content for d in docs],
            },
            timeout=30,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        # results: [{"index": 0, "relevance_score": 0.95}, ...]
        sorted_results = sorted(
            results, key=lambda x: x["relevance_score"], reverse=True
        )
        return [docs[r["index"]] for r in sorted_results[:top_n]]

    except Exception:
        logger.warning("Reranker unavailable, returning original order")
        return docs[:top_n]
