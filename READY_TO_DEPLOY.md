# Ready To Deploy

This file is intentionally brief.

The safest source of truth for local setup is:

- [README.md](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/README.md)
- [QUICKSTART.md](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/QUICKSTART.md)

## Before Sharing Publicly

Make sure:

- `.env` is not tracked
- only `.env.example` is committed
- no real credentials appear in docs
- raw trip archives and extracted CSVs stay local

## Required Secrets

Set these only in your local `.env` or hosting environment:

```bash
NEO4J_URI=neo4j+s://YOUR_INSTANCE.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password_here
NEO4J_DATABASE=neo4j
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
NY_TRAFFIC_API_KEY=optional_511ny_key
API_BASE_URL=http://127.0.0.1:8000
```

## Minimal Local Verification

```bash
PYTHONPATH=. .venv/bin/python scripts/test_neo4j.py
uvicorn app:app --host 127.0.0.1 --port 8000
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```
