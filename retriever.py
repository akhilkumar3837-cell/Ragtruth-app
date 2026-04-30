"""
retriever.py
────────────
Wraps FAISS vectorstore for semantic retrieval.
"""

from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

import config


class Retriever:
    def __init__(self, vectorstore: FAISS, top_k: int = None):
        self.vectorstore = vectorstore
        self.top_k = top_k or config.TOP_K_RETRIEVAL

    def retrieve(self, query: str) -> Tuple[List[Document], List[float]]:
        results = self.vectorstore.similarity_search_with_score(query, k=self.top_k)
        docs   = [r[0] for r in results]
        scores = [float(r[1]) for r in results]
        print(f"[retriever] {len(docs)} chunks retrieved")
        return docs, scores

    def retrieve_texts(self, query: str) -> List[str]:
        docs, _ = self.retrieve(query)
        return [d.page_content for d in docs]

    def format_context(self, query: str) -> str:
        texts = self.retrieve_texts(query)
        return "\n\n".join([f"[Chunk {i+1}]\n{t}" for i, t in enumerate(texts)])