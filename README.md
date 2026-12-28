# SynthLayer (v10)

**Local-first privacy proxy for running AI analytics on sensitive tabular data.**

SynthLayer keeps your real CSV/Excel dataset on your machine. It profiles columns, strips PII, pseudonymizes entities/categories (`STOCK_0001`, `REGION_01`, ...), trains local copula or tree-based synthesizers, evaluates empirical privacy via shadow-model membership inference attacks, and sends only synthetic context to your LLM (local Ollama `gemma3:4b`, Gemini, or Claude). Every SQL query returned by the AI is validated via `sqlglot` AST inspection and executed inside a locked-down, in-memory DuckDB sandbox.

## Quickstart

### macOS (One-Click)
Double-click **`SynthLayer.command`**. First run sets up `~/.synthlayer/venv` automatically; subsequent runs start in seconds.

### Terminal / Any OS
```bash
pip install -e ".[ui,dev]"
synthlayer ui
```

### Run Automated Tests
```bash
pytest -q
```
