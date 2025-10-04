import os
import json
from dotenv import load_dotenv
import ollama

# Load environment variables
load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "nomic-embed-text")


def embed_chunks(chunked_data):
    all_embeddings = {}
    for pdf, chunks in chunked_data.items():
        pdf_embeddings = []
        for chunk in chunks:
            # Call Ollama embedding API (no api_key or base_url)
            response = ollama.embeddings(
                model=OLLAMA_MODEL,
                prompt=chunk
            )
            embedding = response.get('embedding')
            pdf_embeddings.append({
                'text': chunk,
                'embedding': embedding
            })
        all_embeddings[pdf] = pdf_embeddings
        print(f"{pdf}: {len(pdf_embeddings)} embeddings generated")
    return all_embeddings


def main(chunked_data=None):
    output_file = 'ollama_embeddings.json'
    if chunked_data is None:
        input_file = 'chunked_pdf_data.json'
        with open(input_file, 'r', encoding='utf-8') as f:
            chunked_data = json.load(f)
    all_embeddings = embed_chunks(chunked_data)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_embeddings, f)
    print(f"Embeddings saved to {output_file}")


if __name__ == "__main__":
    main() 