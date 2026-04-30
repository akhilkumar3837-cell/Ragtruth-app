"""
ingestion.py
────────────
Handles document loading, chunking, and FAISS index creation.
"""

import os
from pathlib import Path
from typing import List, Optional

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS

# ✅ Correct import — langchain_huggingface (not langchain_community)
from langchain_huggingface import HuggingFaceEmbeddings

import config


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        model_kwargs={"device": config.EMBED_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents_from_dir(directory: str) -> List[Document]:
    docs: List[Document] = []
    path = Path(directory)
    if not path.exists():
        print(f"[ingestion] Directory '{directory}' not found.")
        return docs
    for file in path.rglob("*"):
        if file.suffix == ".txt":
            loader = TextLoader(str(file), encoding="utf-8")
            docs.extend(loader.load())
        elif file.suffix == ".pdf":
            loader = PyPDFLoader(str(file))
            docs.extend(loader.load())
    print(f"[ingestion] Loaded {len(docs)} pages from '{directory}'")
    return docs


def load_texts(texts: List[str], metadatas: Optional[List[dict]] = None) -> List[Document]:
    metadatas = metadatas or [{} for _ in texts]
    return [Document(page_content=t, metadata=m) for t, m in zip(texts, metadatas)]


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingestion] {len(chunks)} chunks created")
    return chunks


def build_faiss_index(chunks: List[Document], save_path: Optional[str] = None) -> FAISS:
    embeddings = get_embeddings()
    print("[ingestion] Building FAISS index …")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        vectorstore.save_local(save_path)
        print(f"[ingestion] Index saved to '{save_path}'")
    return vectorstore


def load_faiss_index(load_path: str) -> FAISS:
    embeddings = get_embeddings()
    # allow_dangerous_deserialization required in newer FAISS versions
    vectorstore = FAISS.load_local(
        load_path, embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"[ingestion] Index loaded from '{load_path}'")
    return vectorstore


def ingest(
    directory: Optional[str] = None,
    texts: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> FAISS:
    if directory:
        docs = load_documents_from_dir(directory)
    elif texts:
        docs = load_texts(texts)
    else:
        raise ValueError("Provide either 'directory' or 'texts'.")
    if not docs:
        raise ValueError("No documents loaded. Check your input.")
    chunks = chunk_documents(docs)
    return build_faiss_index(chunks, save_path=save_path)