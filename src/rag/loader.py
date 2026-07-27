"""MD/PDF/Word 产品手册文档加载器。"""
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_core.documents import Document


def load_documents(docs_dir: str = "docs") -> list[Document]:
    """递归加载目录中所有 MD、PDF、Word 文档。

    Args:
        docs_dir: 产品手册所在目录路径。

    Returns:
        带有 source 元数据的 LangChain Document 列表。
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        return []

    documents: list[Document] = []

    for pdf_file in docs_path.glob("**/*.pdf"):
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())

    for docx_file in docs_path.glob("**/*.docx"):
        loader = Docx2txtLoader(str(docx_file))
        documents.extend(loader.load())

    for md_file in docs_path.glob("**/*.md"):
        loader = TextLoader(str(md_file), encoding="utf-8")
        documents.extend(loader.load())

    return documents
