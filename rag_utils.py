from typing import List, Tuple
import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def load_pdfs(paths: List[str]) -> List[Tuple[str, int, str]]:
    """
    Read multiple PDF files and return a list of page tuples.

    Returns:
        List of tuples: (source_filename, page_number (1-indexed), page_text)
    """
    page_tuples: List[Tuple[str, int, str]] = []

    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        reader = PdfReader(path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                page_tuples.append((os.path.basename(path), i + 1, text))

    return page_tuples


def split_documents(
        page_tuples: List[Tuple[str, int, str]],
        chunk_size: int = 500,
        chunk_overlap: int = 50
) -> List[Document]:
    """
    Convert per-page text into a list of langchain Document chunks,
    preserving metadata (source filename and page number).

    Args:
        page_tuples: list of (source_filename, page_no, page_text)
        chunk_size: max chars per chunk
        chunk_overlap: overlap between consecutive chunks

    Returns:
        docs
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    docs: List[Document] = []
    for source, page_no, page_text in page_tuples:
        metad = {"source": source, "page": page_no}
        page_chunks = splitter.create_documents([page_text], metadatas=[metad])
        docs.extend(page_chunks)

    return docs


def build_vector_db(
        docs: List[Document],
        index_path: str = "faiss_index",
        embedding_model_name: str = "all-MiniLM-L6-v2",
) -> FAISS:
    """
    Build a FAISS index from list of Document objects and save it to disk.

    Args:
        docs: list of Document objects (must have page_content)
        index_path: directory to save FAISS files to
        embedding_model_name: huggingface model id for embeddings

    Returns:
        vector_db: FAISS instance
    """
    if not docs:
        raise ValueError("No document chunks provided to build_vector_db().")

    embeddings = SentenceTransformerEmbeddings(model_name=f"sentence-transformers/{embedding_model_name}")

    vector_db = FAISS.from_documents(docs, embedding=embeddings)

    os.makedirs(index_path, exist_ok=True)
    vector_db.save_local(index_path)

    return vector_db


def load_vector_db(
        index_path: str = "faiss_index",
        embedding_model_name: str = "all-MiniLM-L6-v2",
) -> FAISS:
    """
    Load a FAISS index from disk.

    Returns:
        vector_db: FAISS instance
    """
    embeddings = SentenceTransformerEmbeddings(model_name=f"sentence-transformers/{embedding_model_name}")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index directory not found: {index_path}")

    vector_db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    return vector_db


def add_documents_to_index(
        new_docs: List[Document],
        index_path: str = "faiss_index",
        embedding_model_name: str = "all-MiniLM-L6-v2",
) -> FAISS:
    """
    Load existing FAISS index (if present), add new documents, and save back.
    If index does not exist, create a new one.

    Returns:
        vector_db: FAISS instance with new docs added.
    """
    embeddings = SentenceTransformerEmbeddings(model_name=f"sentence-transformers/{embedding_model_name}")

    if os.path.exists(index_path):
        vector_db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
        vector_db.add_documents(new_docs)
    else:
        vector_db = FAISS.from_documents(new_docs, embedding=embeddings)

    # save updated index
    os.makedirs(index_path, exist_ok=True)
    vector_db.save_local(index_path)

    return vector_db
