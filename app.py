from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from rag_backend import retrieve_context, build_prompt, ask_ollama

app = FastAPI(title="HR Assistance RAG API")


class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = 3


class ContextItem(BaseModel):
    score: float
    metadata: dict
    snippet: str


class QueryResponse(BaseModel):
    query: str
    contexts: List[ContextItem]
    answer: str


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    try:
        context_chunks, results = retrieve_context(req.query, k=req.k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving context: {e}")

    contexts = []
    for doc, score in results:
        contexts.append(ContextItem(score=score, metadata=doc.metadata or {}, snippet=(doc.page_content or "")[:1000]))

    prompt = build_prompt(context_chunks, req.query)
    try:
        answer = ask_ollama(prompt)
    except Exception as e:
        # If LLM call fails, return contexts with an empty answer and a helpful error
        return QueryResponse(query=req.query, contexts=contexts, answer=f"[LLM error] {e}")

    return QueryResponse(query=req.query, contexts=contexts, answer=answer)
