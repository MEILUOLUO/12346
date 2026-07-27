"""基于 BM25 关键词的精确匹配检索。"""
import pickle
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document


class BM25Manager:
    """基于文档语料库的 BM25 关键词检索引擎。

    提供词法搜索能力，与向量语义搜索互补。
    """

    def __init__(self, docs: list[Document]):
        """从文档列表构建 BM25 索引。

        Args:
            docs: 需要建立关键词搜索索引的文档列表。
        """
        self._docs = docs
        if docs:
            tokenized = [self._tokenize(d.page_content) for d in docs]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """适用于中文文本的字符级分词器。"""
        return list(text)

    def search(self, query: str, k: int = 2) -> list[Document]:
        """按关键词相关性搜索文档。

        Args:
            query: 搜索查询字符串。
            k: 返回的 top-k 结果数量。

        Returns:
            top-k 最匹配的文档列表。
        """
        if self._bm25 is None or not self._docs:
            return []
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]
        return [self._docs[i] for i in top_indices]

    def to_dict(self) -> dict:
        """序列化 BM25 索引以便持久化存储。

        Returns:
            包含序列化模型数据的字典。
        """
        return {
            "docs": self._docs,
            "bm25": pickle.dumps(self._bm25) if self._bm25 else None,
        }

    @classmethod
    def from_dict(cls, data: dict, docs: list[Document]) -> "BM25Manager":
        """从序列化数据恢复 BM25 索引。

        Args:
            data: to_dict() 方法序列化的字典。
            docs: 与原始语料库匹配的文档列表。

        Returns:
            恢复后的 BM25Manager 实例。
        """
        instance = cls.__new__(cls)
        instance._docs = docs
        if data.get("bm25"):
            instance._bm25 = pickle.loads(data["bm25"])
        else:
            instance._bm25 = None
        return instance
