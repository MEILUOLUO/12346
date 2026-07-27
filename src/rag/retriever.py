"""混合检索器：向量语义搜索 + BM25 关键词检索 → RRF 融合 → 重排序。"""
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from .vector_store import get_vector_store
from .bm25 import BM25Manager
from .reranker import rerank


def rrf_fusion(
    result_lists: list[list[Document]],
    k: int = 60,
    top_n: int = 6,
) -> list[Document]:
    """倒数排名融合（RRF）：合并多个排序结果列表。

    Args:
        result_lists: 来自不同检索器的已排序文档列表。
        k: RRF 常数（根据研究默认取 60）。
        top_n: 融合后返回的 top 结果数量。

    Returns:
        融合并排序后的文档列表。
    """
    scores: dict[str, tuple[Document, float]] = {}

    for doc_list in result_lists:
        for rank, doc in enumerate(doc_list):
            doc_id = doc.page_content + str(doc.metadata.get("source", ""))
            rrf_score = 1.0 / (k + rank + 1)
            if doc_id in scores:
                _, existing_score = scores[doc_id]
                scores[doc_id] = (doc, existing_score + rrf_score)
            else:
                scores[doc_id] = (doc, rrf_score)

    sorted_docs = sorted(scores.values(), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in sorted_docs[:top_n]]


class HybridRetriever(BaseRetriever):
    """混合检索器：向量相似度 + BM25 关键词 → RRF 融合 → 重排序。"""

    def __init__(self, bm25: BM25Manager):
        """使用 BM25 索引初始化。

        Args:
            bm25: 基于文档语料库构建的 BM25Manager 实例。
        """
        super().__init__()
        self._bm25 = bm25
        self._vector_retriever = get_vector_store().as_retriever(
            search_kwargs={"k": 9}
        )

    def _get_relevant_documents(self, query: str) -> list[Document]:
        """检索并重排序与查询相关的文档。

        流水线：向量检索(k=9) + BM25检索(k=6) → RRF融合(top=10) → 重排序(top=5)

        Args:
            query: 用户的问题。

        Returns:
            经过混合检索和重排序后的 top-5 最相关文档。
        """
        vector_docs: list[Document] = (
            self._vector_retriever.invoke(query)
        )
        bm25_docs: list[Document] = self._bm25.search(query, k=6)

        fused = rrf_fusion([vector_docs, bm25_docs], k=60, top_n=10)

        return rerank(query, fused, top_n=5)
