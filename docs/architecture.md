# Architecture

The diagram describes the current pipeline. The default demo uses a hashing embedder, a lexical reranker and an extractive answerer; local model backends are optional. The demo is not a substitute for authenticated, production-ready access control.

```mermaid
flowchart LR
    A[Synthetic policy documents and ACL] --> B[Parse, chunk and embed]
    B --> C[(PostgreSQL: documents, chunks, RLS)]
    U[Demo user and question] --> API[FastAPI]
    API -->|Transaction-local groups| C
    C --> K[Keyword candidates]
    C --> V[Vector candidates]
    K --> F[Reciprocal rank fusion]
    V --> F
    F --> R[Cross-encoder reranker]
    R --> L[Answer with checked citations]
    L --> U
```

Database access is intended to use a non-owner role. The identity header is only for demonstration: an attacker could choose another demo user, so it must not be used as real authentication. A retrieval request must establish group membership inside its database transaction before accessing protected rows. The project needs full integration and leakage tests before making an end-to-end access-control claim.
