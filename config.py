import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")
LLM_MODEL           = "llama-3.3-70b-versatile"
LLM_TEMPERATURE     = 0.2
LLM_MAX_TOKENS      = 512

EMBED_MODEL         = "BAAI/bge-small-en-v1.5"
EMBED_DEVICE        = "cpu"

CHUNK_SIZE          = 512
CHUNK_OVERLAP       = 64
TOP_K_RETRIEVAL     = 5

NLI_MODEL           = "cross-encoder/nli-deberta-v3-base"
FAITHFULNESS_THRESHOLD = 0.5

FAISS_INDEX_PATH    = "data/faiss_index"
DOCS_PATH           = "data/documents"