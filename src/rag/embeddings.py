"""基于 Ollama bge-m3 的嵌入模型提供器。"""
import os
from langchain_community.embeddings import OllamaEmbeddings


def get_embeddings() -> OllamaEmbeddings:
    """创建配置为 bge-m3 的 OllamaEmbeddings 实例。

    Returns:
        使用 bge-m3:latest 模型的 OllamaEmbeddings实例。
    """
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return OllamaEmbeddings(model="bge-m3:latest", base_url=base_url)
