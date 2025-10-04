# import json
# import faiss
# import numpy as np
# import ollama

# # Load metadata
# with open('faiss_metadata.json', 'r', encoding='utf-8') as f:
#     metadata = json.load(f)

# print(f"Total indexed vectors: {len(metadata)}\n")

# # Print the first 5 indexed entries
# print("First 5 indexed entries:")
# for i, entry in enumerate(metadata[:5]):
#     print(f"Index {i}: PDF = {entry['pdf']}, Text = {entry['text'][:100]}...")

# # Load FAISS index
# index = faiss.read_index('faiss_index.bin')

# # Example: Embed a query and search the index
# query = "What is the leave policy?"
# response = ollama.embeddings(model='nomic-embed-text', prompt=query)
# query_vec = np.array(response['embedding'], dtype='float32').reshape(1, -1)

# D, I = index.search(query_vec, k=5)
# print("\nTop 5 similar chunks for query: 'What is the leave policy?'")
# for idx in I[0]:
#     print(f"Index {idx}: PDF = {metadata[idx]['pdf']}, Text = {metadata[idx]['text'][:100]}...") 


import sqlite3
print(sqlite3.sqlite_version)