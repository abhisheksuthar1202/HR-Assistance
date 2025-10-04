import os
import json
from langchain.text_splitter import RecursiveCharacterTextSplitter

PDF_FOLDER = 'data'
OUTPUT_FILE = 'chunked_pdf_data.json'

# Extract text from each page of a PDF
def extract_pdf_text_structured(pdf_path):
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        raise ImportError("PyPDF2 is required for PDF extraction. Please install it with 'pip install PyPDF2'.")
    reader = PdfReader(pdf_path)
    return [page.extract_text() or '' for page in reader.pages]

if __name__ == "__main__":
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith('.pdf')]
    print('PDFs to process:', pdf_files)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    chunked_data = {}

    for pdf in pdf_files:
        path = os.path.join(PDF_FOLDER, pdf)
        pages = extract_pdf_text_structured(path)
        all_chunks = []
        for page_text in pages:
            page_chunks = text_splitter.split_text(page_text)
            all_chunks.extend(page_chunks)
        chunked_data[pdf] = all_chunks
        print(f"{pdf}: {len(all_chunks)} chunks generated")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(chunked_data, f)
    print(f"Chunked data saved to {OUTPUT_FILE}")

    # Directly call embedding after chunking
    # from embed_with_ollama import main as embed_main
    # embed_main(chunked_data=chunked_data) 