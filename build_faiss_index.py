import os
import json
from langchain_community.vectorstores.faiss import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

# Load environment variables (optional for file paths)
load_dotenv()
EMBEDDINGS_FILE = os.getenv('EMBEDDINGS_FILE', 'ollama_embeddings.json')
INDEX_DIR = 'indexes'
FAISS_INDEX_DIR = os.path.join(INDEX_DIR, 'faiss_langchain_index')

if __name__ == "__main__":
    # Load your embeddings
    with open(EMBEDDINGS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    docs = []
    for pdf, chunks in data.items():
        for entry in chunks:
            docs.append(Document(page_content=entry['text'], metadata={'pdf': pdf}))

    embedding_function = OllamaEmbeddings(model="nomic-embed-text")

    # Build the FAISS index using LangChain
    db = FAISS.from_documents(docs, embedding_function)

    # Ensure the index directory exists
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

    # Save the FAISS index and metadata using LangChain's save_local
    db.save_local(FAISS_INDEX_DIR)
    print(f"LangChain FAISS index and metadata saved to {FAISS_INDEX_DIR}")

    # Print a preview of the first 3 indexed documents
    print("\nPreview of first 3 indexed documents:")
    for i, doc in enumerate(docs[:3], 1):
        print(f"Document {i}:")
        print(f"  Metadata: {doc.metadata}")
        print(f"  Content: {doc.page_content[:200]}...\n")



   