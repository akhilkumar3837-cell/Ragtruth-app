"""
scorer.py
─────────
NLI-based faithfulness scorer using DeBERTa.

For each sentence in the generated answer, we check whether it is
ENTAILED, NEUTRAL, or CONTRADICTED by the retrieved context chunks.

Faithfulness Score = (entailed sentences) / (total sentences)

A score close to 1.0 means every claim is grounded in the context.
A score close to 0.0 means the answer is mostly hallucinated.
"""

import re
from dataclasses import dataclass, field
from typing import List

from transformers import pipeline

import config


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class SentenceVerdict:
    sentence: str
    label: str          # "ENTAILMENT", "NEUTRAL", "CONTRADICTION"
    score: float        # Confidence of the NLI prediction
    is_grounded: bool   # True if ENTAILMENT


@dataclass
class FaithfulnessResult:
    faithfulness_score: float
    verdicts: List[SentenceVerdict]
    num_entailed: int
    num_neutral: int
    num_contradicted: int
    is_hallucinated: bool
    label: str = field(init=False)

    def __post_init__(self):
        if self.faithfulness_score >= 0.75:
            self.label = "✅ Faithful"
        elif self.faithfulness_score >= config.FAITHFULNESS_THRESHOLD:
            self.label = "⚠️ Partially Faithful"
        else:
            self.label = "❌ Hallucinated"


# ── Scorer Class ──────────────────────────────────────────────────────────────

class HallucinationScorer:
    """
    NLI-based hallucination detector.

    Loads DeBERTa-v3 NLI model once and scores answers on demand.
    """

    def __init__(self):
        print("[scorer] Loading NLI model — this may take 30–60s on first run …")
        self.nli = pipeline(
            "zero-shot-classification",
            model=config.NLI_MODEL,
            device=-1,   # CPU; change to 0 for GPU
        )
        # ✅ FIX: hypothesis_template must contain '{}' as a placeholder for the label.
        # The premise (context) is passed as the first arg; the hypothesis is built
        # by the pipeline using this template with each candidate label substituted in.
        self.candidate_labels = ["entailment", "neutral", "contradiction"]
        self.hypothesis_template = "This example is {}."
        print("[scorer] NLI model ready.")

    # ── Sentence Splitting ────────────────────────────────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    # ── Core Scoring ──────────────────────────────────────────────────────────

    def score_sentence(self, sentence: str, context: str) -> SentenceVerdict:
        """
        Run NLI between one answer sentence and the full context.

        The pipeline treats `context` as the premise and classifies it against
        the candidate labels via the hypothesis template.
        We prepend the sentence to the context so the model sees:
        'Claim: <sentence>. Context: <context>' as the premise.
        """
        # Build a combined premise so the model evaluates claim vs context
        premise = f"Claim: {sentence} Context: {context}"

        result = self.nli(
            premise,
            self.candidate_labels,
            hypothesis_template=self.hypothesis_template,
            multi_label=False,
        )

        top_label = result["labels"][0].upper()
        top_score = result["scores"][0]

        return SentenceVerdict(
            sentence=sentence,
            label=top_label,
            score=round(top_score, 4),
            is_grounded=(top_label == "ENTAILMENT"),
        )

    def score(self, answer: str, context_chunks: List[str]) -> FaithfulnessResult:
        """
        Score an entire answer against the retrieved context.

        Args:
            answer:         The LLM-generated answer string.
            context_chunks: List of retrieved text chunks.

        Returns:
            FaithfulnessResult with per-sentence verdicts and an overall score.
        """
        # Concatenate chunks into one context string (truncated for NLI input limit)
        full_context = " ".join(context_chunks)[:1500]

        sentences = self._split_sentences(answer)
        if not sentences:
            sentences = [answer]

        verdicts: List[SentenceVerdict] = []
        for sent in sentences:
            verdict = self.score_sentence(sent, full_context)
            verdicts.append(verdict)

        num_entailed     = sum(1 for v in verdicts if v.label == "ENTAILMENT")
        num_neutral      = sum(1 for v in verdicts if v.label == "NEUTRAL")
        num_contradicted = sum(1 for v in verdicts if v.label == "CONTRADICTION")

        faithfulness_score = num_entailed / len(verdicts) if verdicts else 0.0

        return FaithfulnessResult(
            faithfulness_score=round(faithfulness_score, 4),
            verdicts=verdicts,
            num_entailed=num_entailed,
            num_neutral=num_neutral,
            num_contradicted=num_contradicted,
            is_hallucinated=faithfulness_score < config.FAITHFULNESS_THRESHOLD,
        )