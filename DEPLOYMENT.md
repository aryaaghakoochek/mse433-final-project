# Deployment Notes

This project is easiest to evaluate locally, but it can also be split into:

- a FastAPI backend
- a Streamlit frontend

Use [README.md](/Users/aryaaghakoochek/Desktop/Context%20Graph/context-graphs/README.md) as the main setup guide. This file only lists the deployment-specific ideas.

## Backend

The backend entrypoint is:

```bash
uvicorn app:app --host 0.0.0.0 --port $PORT
```

Required environment variables:

```bash
NEO4J_URI=neo4j+s://YOUR_INSTANCE.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password_here
NEO4J_DATABASE=neo4j
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
NY_TRAFFIC_API_KEY=optional_511ny_key
```

## Frontend

The frontend entrypoint is:

```bash
streamlit run streamlit_app.py --server.port 8501
```

Required frontend secret:

```toml
API_BASE_URL = "https://your-backend-url"
```

## Public Sharing Checklist

- keep `.env` out of git
- keep only placeholder values in `.env.example`
- do not commit raw Citi Bike archives
- do not commit extracted trip CSVs
- verify `GET /health` works after deployment
- verify the Streamlit app can load `Recommended Moves`
