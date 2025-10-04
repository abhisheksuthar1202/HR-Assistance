from rag_backend import retrieve_context, build_prompt, ask_ollama


def main():
    print("HR Assistance CLI (RAG — run backend logic)")
    while True:
        query = input("\nEnter your HR question (or 'exit' to quit): ")
        if query.lower() == "exit":
            break

        context_chunks, results = retrieve_context(query, k=3)

        if not results:
            print("No relevant documents found in the index.")
            continue

        # Build prompt from retrieved context and ask the LLM via backend
        prompt = build_prompt(context_chunks, query)
        llm_answer = ask_ollama(prompt)
        # Print only the final LLM-generated answer
        print("\n[LLM Answer]\n")
        print(llm_answer)


if __name__ == "__main__":
    main()