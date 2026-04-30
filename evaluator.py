"""
evaluator.py
────────────
Runs RAGAS evaluation metrics on a batch of QA samples.

Metrics computed:
  • Faithfulness       — Are claims grounded in context?
  • Answer Relevancy   — Does the answer address the question?
  • Context Recall     — Does the context cover the ground truth?
  • Context Precision  — Is retrieved context relevant?
"""

from typing import List, Dict, Optional
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)


def run_ragas_evaluation(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Run RAGAS evaluation on a list of QA samples.

    Args:
        questions:     List of user questions.
        answers:       List of generated answers.
        contexts:      List of retrieved chunk lists (one list per question).
        ground_truths: Optional reference answers for context_recall metric.

    Returns:
        DataFrame with per-sample RAGAS scores.
    """
    data = {
        "question":   questions,
        "answer":     answers,
        "contexts":   contexts,
    }

    metrics = [faithfulness, answer_relevancy]

    if ground_truths:
        data["ground_truth"] = ground_truths
        metrics += [context_recall, context_precision]

    dataset = Dataset.from_dict(data)

    print(f"[evaluator] Running RAGAS on {len(questions)} samples …")
    result = evaluate(dataset, metrics=metrics)
    df = result.to_pandas()

    print("\n── RAGAS Summary ──────────────────────────────")
    for col in df.columns:
        if col not in ("question", "answer", "contexts", "ground_truth"):
            print(f"  {col:25s}: {df[col].mean():.4f}")
    print("───────────────────────────────────────────────\n")

    return df


def run_custom_evaluation(
    questions: List[str],
    answers: List[str],
    faithfulness_scores: List[float],
    refused: List[bool],
) -> pd.DataFrame:
    """
    Custom evaluation combining our NLI scorer with RAGAS.

    Returns a summary DataFrame with all metrics.
    """
    rows = []
    for i, (q, a, fs, ref) in enumerate(
        zip(questions, answers, faithfulness_scores, refused)
    ):
        rows.append({
            "id":                i + 1,
            "question":          q,
            "answer":            a[:120] + "…" if len(a) > 120 else a,
            "faithfulness_score": round(fs, 3),
            "refused":           ref,
            "verdict":           (
                "Refused"       if ref          else
                "Faithful"      if fs >= 0.75   else
                "Partial"       if fs >= 0.5    else
                "Hallucinated"
            ),
        })

    df = pd.DataFrame(rows)

    print("\n── Custom Evaluation Summary ───────────────────")
    print(f"  Total samples     : {len(df)}")
    print(f"  Avg faithfulness  : {df['faithfulness_score'].mean():.3f}")
    print(f"  Refused answers   : {df['refused'].sum()} / {len(df)}")
    print(f"  Faithful (≥0.75)  : {(df['faithfulness_score'] >= 0.75).sum()}")
    print(f"  Hallucinated (<0.5): {(df['faithfulness_score'] < 0.5).sum()}")
    print("────────────────────────────────────────────────\n")

    return df
