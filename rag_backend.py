from langchain_community.vectorstores.faiss import FAISS
from langchain_ollama import OllamaEmbeddings
import os
import requests
from dotenv import load_dotenv
load_dotenv()

INDEX_DIR = 'indexes/faiss_langchain_index'
OLLAMA_API_URL = os.getenv('OLLAMA_API_URL', 'http://localhost:11434/api/generate')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'llama3')

# Load index and embedding function once (for efficiency)
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
embedding_function = OllamaEmbeddings(model=EMBED_MODEL)
faiss_db = FAISS.load_local(INDEX_DIR, embedding_function, allow_dangerous_deserialization=True)

def retrieve_context(query, k=3):
    """Run similarity search and return (context_chunks, results).

    results is the list returned by LangChain's similarity_search_with_score
    (list of (Document, score)). This keeps the caller (`test_rag_cli.py`)
    compatible with unpacking (doc, score).
    """
    results = faiss_db.similarity_search_with_score(query, k=k)
    context_chunks = []
    for doc, _ in results:
        context_chunks.append(doc.page_content)
    return context_chunks, results

def build_prompt(context_chunks, query):
    """Build a prompt from context chunks and the user query.

    This version intentionally omits chat history and focuses only on the
    retrieved context and the current user question.
    """
    context = "\n\n".join(context_chunks)

    return (
        "You are a friendly, empathetic, and highly professional HR assistant. "
        "Your primary goal is to provide clear, concise, and helpful answers to user questions. "
        "Prioritize information from the provided company documents (context below). "
        "If a question is outside the scope of these documents, or if you cannot find a definitive answer in the context, "
        "please politely state that you don't have enough information from the company documents to provide a definitive response, "
        "but you can use your general knowledge to offer a helpful, relevant answer if appropriate. "
        "Always maintain a polite, respectful, and helpful tone. "
        "After answering, offer to assist further if the user has more questions.\n\n"
        f"Context:\n{context}\n\nUser question: {query}\n\nAnswer:"
    )

def ask_ollama(prompt):
    # Send prompt to Ollama (attempt normal non-streaming response first)
    # Request a non-streaming response when possible and set a timeout to avoid hangs
    try:
        response = requests.post(
            OLLAMA_API_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=30,
        )
    except TypeError:
        # If the Ollama API doesn't accept 'stream' in the JSON payload, fall back
        response = requests.post(
            OLLAMA_API_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt},
            timeout=30,
        )
    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        print("Ollama API error:", response.text)
        raise
    # Handle streaming/multi-line JSON
    import json

    # First try to parse a normal JSON response. The API may return either a
    # dict with a 'response' field or a list of JSON objects (stream-joined).
    try:
        data = response.json()
        # If a dict with a 'response' field
        if isinstance(data, dict) and data.get("response"):
            return data.get("response")
        # If a list of fragments (some APIs return a list), assemble them
        if isinstance(data, list):
            parts = []
            for item in data:
                if isinstance(item, dict) and item.get("response"):
                    parts.append(item.get("response"))
            if parts:
                return "".join(parts)
    except Exception:
        # Not JSON or not in expected format; fall back to streaming-line assembly
        pass

    # Fallback: assemble JSON-per-line streaming responses without printing fragments
    try:
        lines = response.text.strip().splitlines()
        answer = "".join(json.loads(line).get("response", "") for line in lines)
        return answer if answer.strip() else "[No response from LLM]"
    except Exception:
        # As a last resort, return raw text
        return response.text