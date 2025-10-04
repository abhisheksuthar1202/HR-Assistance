from langchain_community.vectorstores.faiss import FAISS
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
import os
import requests

# Load environment variables (optional for file paths)
load_dotenv()
INDEX_DIR = 'indexes/faiss_langchain_index'
OLLAMA_API_URL = os.getenv('OLLAMA_API_URL', 'http://localhost:11434/api/generate')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'llama3')

if __name__ == "__main__":
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    # Load the FAISS index and metadata using LangChain
    faiss_db = FAISS.load_local(INDEX_DIR, embedding_function, allow_dangerous_deserialization=True)

    # Prompt user for a query
    query = input("Enter your search query: ")
    print(f"\nTop 3 results for query: '{query}'\n" + "="*60)
    results_with_scores = faiss_db.similarity_search_with_score(query, k=3)
    context_chunks = []
    for i, (doc, score) in enumerate(results_with_scores, 1):
        print(f"Result {i} (Similarity Score: {score:.4f})")
        print("-" * 60)
        print(f"PDF: {doc.metadata.get('pdf', 'N/A')}")
        print(f"Content Preview:\n{doc.page_content[:400]}...")
        print("=" * 60)
        context_chunks.append(doc.page_content)

    # Build the prompt for the LLM
    context = "\n\n".join(context_chunks)
    llm_prompt = f"You are an HR assistant. Use the following context from company documents to answer the user's question.\n\nContext:\n{context}\n\nUser question: {query}\n\nAnswer:"

    # Send the prompt to the Ollama LLM
    print("\n[LLM Response]\n" + "-"*60)
    try:
        response = requests.post(
            OLLAMA_API_URL,
            json={"model": OLLAMA_MODEL, "prompt": llm_prompt}
        )
        response.raise_for_status()
        answer = response.json().get("response", "[No response from LLM]")
        print(answer)
    except Exception as e:
        print(f"Error communicating with Ollama LLM: {e}") 