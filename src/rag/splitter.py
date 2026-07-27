"""针对中文产品文档配置的文本分割器。"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_splitter(
    chunk_size: int = 400, chunk_overlap: int = 50
) -> RecursiveCharacterTextSplitter:
    """创建针对中文文本调优的递归字符分割器。

    Args:
        chunk_size: 最大块大小（字符数）。
        chunk_overlap: 相邻块之间的重叠字符数。

    Returns:
        配置好的 RecursiveCharacterTextSplitter 实例。
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
