"""
pipeline.py
───────────
TruthRAG end-to-end pipeline.

Orchestrates: Retrieve → Generate → Score → Gate

Usage:
    from pipeline import TruthRAGPipeline

    pipe = TruthRAGPipeline(vectorstore)
    result = pipe.query("What is the attention mechanism?")
    print(result["answer"])
    print(result["faithfulness_score"])
"""

from typing import List, Optional
from langchain_community.vectorstores import FAISS

# FIX: imports were pointing to non-existent subpackages (rag.retriever,
#      rag.generator, hallucination.scorer). All modules are flat in this project.
from retriever import Retriever
from generator import Generator
from scorer import HallucinationScorer, FaithfulnessResult


class TruthRAGPipeline:
    """
    Full RAG pipeline with hallucination detection.

    Two-pass approach:
      Pass 1: Generate answer from context.
      Pass 2: Score faithfulness with NLI.
      Gate:   Optionally refuse if score < threshold.
    """

    def __init__(
        self,
        vectorstore: FAISS,
        use_faithfulness_gate: bool = True,
    ):
        self.retriever   = Retriever(vectorstore)
        self.generator   = Generator()
        self.scorer      = HallucinationScorer()
        self.use_gate    = use_faithfulness_gate

    def query(self, question: str) -> dict:
        """
        Run the full TruthRAG pipeline for a single question.

        Returns:
            {
                "question":           str,
                "answer":             str,
                "raw_answer":         str,
                "context_chunks":     List[str],
                "retrieval_scores":   List[float],
                "faithfulness":       FaithfulnessResult,
                "faithfulness_score": float,
                "refused":            bool,
            }
        """
        # ── Step 1: Retrieve ─────────────────────────────────────────────────
        docs, ret_scores = self.retriever.retrieve(question)
        context_chunks   = [d.page_content for d in docs]

        # ── Step 2: Generate (no gate yet — score first) ─────────────────────
        gen_result = self.generator.generate(
            question=question,
            context_chunks=context_chunks,
        )
        raw_answer = gen_result["answer"]

        # ── Step 3: Score Faithfulness ────────────────────────────────────────
        faith_result: FaithfulnessResult = self.scorer.score(
            answer=raw_answer,
            context_chunks=context_chunks,
        )

        # ── Step 4: Apply Gate ────────────────────────────────────────────────
        if self.use_gate and faith_result.is_hallucinated:
            gated_result = self.generator.generate(
                question=question,
                context_chunks=context_chunks,
                faithfulness_score=faith_result.faithfulness_score,
            )
            final_answer = gated_result["answer"]
            refused      = gated_result["refused"]
        else:
            final_answer = raw_answer
            refused      = False

        return {
            "question":           question,
            "answer":             final_answer,
            "raw_answer":         raw_answer,
            "context_chunks":     context_chunks,
            "retrieval_scores":   ret_scores,
            "faithfulness":       faith_result,
            "faithfulness_score": faith_result.faithfulness_score,
            "refused":            refused,
        }

    def batch_query(self, questions: List[str]) -> List[dict]:
        """Run the pipeline on multiple questions."""
        results = []
        for i, q in enumerate(questions):
            print(f"\n[pipeline] Processing {i+1}/{len(questions)}: {q[:60]}…")
            results.append(self.query(q))
        return results