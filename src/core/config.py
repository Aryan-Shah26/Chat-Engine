from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    critic_model: str = "openai/gpt-oss-20b"  # fast model for critic + verification calls
    # gpt-oss models spend max_tokens on hidden reasoning before answering, so a tiny
    # budget (e.g. the critic's 5) returns "". Headroom is added on top of each call's budget.
    # For a non-reasoning model set REASONING_EFFORT="" and REASONING_HEADROOM=0.
    reasoning_effort: str = "low"
    reasoning_headroom: int = 1024
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    data_dir: str = "data"
    default_top_k: int = 5

    # Ingestion/retrieval knobs. Defaults = variant `combo_a` from benchmark/ABLATIONS.md; benchmark/ablate.py overrides them.
    pdf_sort_text: bool = False       # reading order for two-column PDFs (True interleaves columns); affects newly ingested docs only
    reflow_text: bool = False         # join hard line wraps inside a paragraph before chunking
    chunk_size: int = 1000            # characters
    chunk_overlap: int = 200
    include_tables: bool = True       # PyMuPDF table chunks (noisy on academic papers)
    bm25_tokenizer: str = "regex"     # lowercase word tokens, stopwords dropped; "whitespace" = LangChain default
    rrf_dense_weight: float = 1.0     # <1 down-weights dense vs BM25 in the first-stage fusion
    rerank_candidates: int = 20       # rerank only the top-N fused candidates (~3x faster, same recall); 0 = all

    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")


settings = Settings()
