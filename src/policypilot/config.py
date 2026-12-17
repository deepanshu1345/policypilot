"""Single source of configuration. Nothing else reads os.environ."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # The API connects as a non-owner role so row-level security cannot be
    # bypassed. Migrations run as the owner, through the sync URL.
    database_url: str = "postgresql+asyncpg://policypilot_app:app@localhost:55433/policypilot"
    sync_database_url: str = "postgresql://policypilot:policypilot@localhost:55433/policypilot"

    embedding_backend: str = "hashing"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # 'lexical' needs no download and is the default so that a fresh clone and
    # CI can run the whole pipeline; 'cross-encoder' is the real reranker.
    reranker_backend: str = "lexical"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path = Path(".models")
    embedding_dimensions: int = 384
    embedding_batch_size: int = 64

    # 'demo' quotes the best extract and needs no key; 'anthropic' is the real one.
    llm_provider: str = "demo"
    anthropic_model: str = "claude-sonnet-4-5"
    llm_timeout_seconds: float = 30.0
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    chunk_target_tokens: int = 350
    chunk_overlap_tokens: int = 50

    vector_top_k: int = 30
    keyword_top_k: int = 30
    rrf_k: int = 60
    fusion_top_k: int = 20
    rerank_top_k: int = 8
    # Measured over the 40 answerable eval questions and a set of out-of-scope
    # and unauthorized-probe ones, with the lexical reranker. On its own this
    # floor let through matches on a single ubiquitous word like "policy",
    # which recurs in every document of a policy corpus; min_coverage below
    # closes that gap. See docs/results.md for the measured refusal numbers
    # with both gates active. A cross-encoder does not have this failure —
    # it scores whether the extract answers the question, not word
    # recurrence — which is the reason to run one in earnest.
    min_rerank_score: float = 1.2

    # Second gate, lexical backend only: raw coverage of the question's unique
    # terms, independent of the length-damped composite score above. A word
    # like "policy" or "procedure" recurring across the whole corpus inflates
    # the composite score for anything; it cannot inflate coverage past what
    # the chunk actually shares with the question. Swept directly against
    # retrieval, not the composite score, over 20 leak probes, 6 out-of-scope
    # questions and 40 answerable ones: 0.55 was the first value tried that
    # refused all 20 leak probes, but it also refused a real answerable
    # question ("how long do I have to submit receipts") because every word
    # in it but "submit" and "receipt" was treated as meaningful; adding
    # "have", "has", "had" and "long" to the stop list fixed that answer and
    # cost two leak refusals back (18/20, 6/6 out-of-scope, 29/40 answerable).
    # Bounded v1 stops here — see docs/v1-evaluation.md for the final run and
    # the two unrefused probes as a stated limitation, not a data leak.
    min_coverage: float = 0.55

    docs_dir: Path = Path("data/docs")
    acl_file: Path = Path("data/config/acl.yaml")
    users_file: Path = Path("data/config/users.yaml")

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def owner_async_database_url(self) -> str:
        """The owner role over the async driver, for ingestion.

        Ingestion writes, and the application role is read-only by design, so
        it cannot use `database_url`. Derived from the one owner URL rather
        than configured separately: two settings for one credential drift.
        """
        return self.sync_database_url.replace("postgresql://", "postgresql+asyncpg://", 1)

    @property
    def docs_path(self) -> Path:
        return self.resolve(self.docs_dir)

    @property
    def acl_path(self) -> Path:
        return self.resolve(self.acl_file)

    @property
    def users_path(self) -> Path:
        return self.resolve(self.users_file)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
