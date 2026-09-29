# Triple Extraction, Ollama API, and Graph Embeddings

This private repository is the development home for a three-stage pipeline:

1. extract triples from source material;
2. call Ollama-compatible APIs for extraction, enrichment, or evaluation;
3. build graph embeddings from the resulting knowledge graph.

## Repository conventions

- Keep application code, configuration templates, tests, and reproducibility notes in Git.
- Put local scratch work and generated outputs in `work/` and `outputs/`; they are deliberately not committed.
- Keep credentials and machine-specific settings in `.env`, created from `.env.example`.
- Do not push directly to `main`. Make a branch and open a pull request for any substantial change.

## Proposed layout

```text
src/                 application code
tests/               automated tests
configs/             versioned configuration templates
data/                small, shareable input or fixture data
docs/                architecture and experiment notes
work/                local scratch space (ignored)
outputs/             generated outputs (ignored)
```

The precise dependency-management file will be added after the project source is placed here (for example `requirements.txt`, `pyproject.toml`, or an environment file).

## Web ChatGPT + GitHub workflow

1. In ChatGPT on the web, connect GitHub and grant access only to this private repository.
2. Ask a review conversation to inspect a focused module or pull request. Give each parallel conversation a separate scope.
3. Have the web conversation create a branch and pull request rather than pushing to `main`.
4. Pull the branch locally, inspect the diff, and run the applicable extraction/API/embedding tests.
5. Commit test logs or a concise issue report when a follow-up is needed; never commit secrets or large generated artifacts.

Google Drive mirroring is intentionally not enabled. It can be added later as a source-only snapshot, never as the active development or build directory.
