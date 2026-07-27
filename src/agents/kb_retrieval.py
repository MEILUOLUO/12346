"""知识库检索子智能体 — 权重 0.8。复用 RAG 流水线：向量+BM25→RRF→重排序→LLM总结。"""
import os
import time
import pickle
import logging
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from . import AgentResult
from ..rag.retriever import HybridRetriever
from ..rag.bm25 import BM25Manager

logger = logging.getLogger(__name__)

_LLM_CONFIG = {
    "model": "deepseek-v4-flash",
    "api_key": os.environ.get("DEEPSEEK_API_KEY"),
    "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    "temperature": 0.3,
}


def _load_bm25() -> BM25Manager:
    """从磁盘加载 BM25 索引，失败则返回空索引。"""
    index_path = os.path.join(
        os.environ.get("CHROMA_DB_DIR", "./chroma_db"), "bm25_index.pkl"
    )
    try:
        if os.path.exists(index_path):
            with open(index_path, "rb") as f:
                data = pickle.load(f)
            return BM25Manager.from_dict(data, data.get("docs", []))
    except Exception:
        pass
    return BM25Manager([])


async def retrieve_kb(query: str) -> AgentResult:
    """混合检索知识库文档，返回总结和来源。"""
    t0 = time.perf_counter()
    logger.info("开始知识库检索: query=%s...", query[:50])

    try:
        # Step 1: 混合检索
        bm25 = _load_bm25()
        retriever = HybridRetriever(bm25)
        docs: list[Document] = await retriever.ainvoke(query)

        if not docs:
            dt = int((time.perf_counter() - t0) * 1000)
            return AgentResult(
                agent="kb", status="done",
                summary="知识库中未找到相关内容，建议尝试网络搜索或转人工协助。",
                sources=[], elapsed_ms=dt,
            )

        # Step 2: LLM 总结
        llm = ChatOpenAI(**_LLM_CONFIG)
        context = "\n\n".join(
            f"[来源{i+1}: {d.metadata.get('source', '未知')}]\n{d.page_content}"
            for i, d in enumerate(docs)
        )
        prompt = (
            f"根据以下知识库内容回答用户问题。如果知识库无法回答，就说不知道。\n\n"
            f"知识库内容:\n{context}\n\n用户问题: {query}"
        )
        resp = await llm.ainvoke(prompt)
        summary = resp.content.strip()

        sources = [
            {"content": d.page_content[:200],
             "source": d.metadata.get("source", "未知")}
            for d in docs
        ]

        dt = int((time.perf_counter() - t0) * 1000)
        logger.info("知识库检索完成: elapsed=%.1fs docs=%d", dt / 1000, len(docs))
        return AgentResult(
            agent="kb", status="done", summary=summary,
            sources=sources, elapsed_ms=dt,
        )

    except Exception as e:
        dt = int((time.perf_counter() - t0) * 1000)
        logger.error("知识库检索失败: %s", e)
        return AgentResult(
            agent="kb", status="error",
            error=f"知识库检索失败: {str(e)}", elapsed_ms=dt,
        )
