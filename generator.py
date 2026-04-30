from typing import List, Optional
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage
import config

SYSTEM_PROMPT = """You are TruthRAG, a precise and honest Q&A assistant.
RULES:
1. Answer ONLY using the provided context. Do not use outside knowledge.
2. If context is insufficient, say: "I cannot reliably answer this from the provided context."
3. Be concise and factual.
"""

ANSWER_TEMPLATE = """Context:
{context}

Question: {question}

Answer strictly based on the context above:"""


class Generator:
    def __init__(self):
        if not config.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY not set. Add it to your .env file.\n"
                "Get a free key at https://console.groq.com/"
            )
        self.llm = ChatGroq(
            api_key=config.GROQ_API_KEY,
            model_name=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

    def generate(self, question: str, context_chunks: List[str],
                 faithfulness_score: Optional[float] = None) -> dict:

        # Faithfulness gate — refuse low-confidence answers
        if (faithfulness_score is not None
                and faithfulness_score < config.FAITHFULNESS_THRESHOLD):
            return {
                "answer": (
                    f"⚠️ I cannot reliably answer this question. "
                    f"The faithfulness score ({faithfulness_score:.2f}) is below "
                    f"the threshold ({config.FAITHFULNESS_THRESHOLD}). "
                    f"The retrieved context does not sufficiently support an answer."
                ),
                "refused": True,
                "context_used": context_chunks,
            }

        context = "\n\n".join(
            [f"[Chunk {i+1}]: {c}" for i, c in enumerate(context_chunks)]
        )
        prompt = ANSWER_TEMPLATE.format(context=context, question=question)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        # ✅ FIX: use .invoke() not direct call — llm(messages) is deprecated
        response = self.llm.invoke(messages)
        return {
            "answer": response.content.strip(),
            "refused": False,
            "context_used": context_chunks,
        }