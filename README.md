# PolicyPilot

PolicyPilot is a work-in-progress document question-answering service designed to retrieve only policies a user is allowed to read and provide citations. Its fictional Northwind Labs corpus explores how access controls interact with retrieval.

## Current status

The synthetic dataset contains 40 documents (36 Markdown and 4 PDFs), a document access manifest, six demo users and 60 evaluation questions, including 20 unauthorized-access probes. The schema, row-level security, chunking and ranking components are under development alongside the ingestion and retrieval service. The end-to-end question-answering flow and the leakage evaluation are not yet complete.

The selected demo user is passed in a header. **This is not real authentication:** it must not be used to protect real documents. The documents, names and policy amounts in this repository are fictional.

## Verify the dataset

With the project dependencies installed, run:

```sh
uv run pytest tests/e2e/test_corpus.py -q
```

The tests check document paths, metadata, readable PDF text, ACL coverage and whether the question set's intended access matches the manifest. They do not prove that the running service enforces permissions; that requires the database and end-to-end tests.

See [architecture](docs/architecture.md) and [the project specification](docs/spec.md). Full run instructions and measured retrieval results will be added when the service is integrated.

## License

MIT
