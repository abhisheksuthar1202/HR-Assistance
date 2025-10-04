# HR-Assistance
HR Assistance streamlines the processing and searchability of HR handbooks, making it easy for teams to access and retrieve HR information quickly.

## FastAPI service

Start a FastAPI HTTP server that exposes a `/query` endpoint which runs the RAG retrieval and LLM answer flow.

1. Install dependencies (use a virtual environment):

```powershell
python -m pip install -r .\requirments.txt
```

2. Ensure Ollama or your LLM endpoint is running and set environment variables in `.env` if needed:

```
OLLAMA_API_URL=http://localhost:11434/api/generate
OLLAMA_MODEL=llama3
OLLAMA_EMBED_MODEL=nomic-embed-text
```

3. Run the server:

```powershell
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

4. Example request (curl):

```powershell
curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d '{"query":"What is the leave policy?","k":3}'
```
