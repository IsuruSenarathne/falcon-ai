"""Model configuration constants."""

# LLM Models
LLM_MAIN_MODEL = "qwen3.6:35b"  # Used for RAG service — must support tool calling
LLM_LIGHT_MODEL = "qwen3.6:35b"  # Used for search and task breakdown

# Embedding Model
EMBEDDING_MODEL = "mxbai-embed-large"