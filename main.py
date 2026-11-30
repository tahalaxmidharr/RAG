from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_PATH,
    LLM_MODEL,
    RETRIEVAL_K,
    TEMPERATURE,
)


def main():
    print("=" * 70)
    print("                    RAG STUDY ASSISTANT")
    print("=" * 70)

    vector_db_path = input("\nEnter the path for the vector database: ").strip()
    print("\n1. Create a new vector database")
    print("2. Load an existing vector database")
    choice = input("\nEnter choice (1/2): ").strip()

    if choice == "1":
        from ingestor import ingest_sources

        source_path = input("\nEnter the path to your study material folder: ").strip()
        vector_db = ingest_sources(
            source_path=source_path,
            vector_db_path=vector_db_path,
            embedding_model_path=EMBEDDING_MODEL_PATH,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
    elif choice == "2":
        from embedder import create_embedding_model, load_vector_database

        embedding_model = create_embedding_model(EMBEDDING_MODEL_PATH)
        vector_db = load_vector_database(vector_db_path, embedding_model)
    else:
        print("Invalid choice. Enter 1 or 2.")
        return

    from generator import create_llm, generate_answer
    from prompts import get_prompt
    from retrieval import retrieve_documents

    llm = create_llm(LLM_MODEL, temperature=TEMPERATURE)
    prompt_template = get_prompt()
    print("\nRAG system ready. Type 'exit' or 'quit' to close.")

    while True:
        query = input("\nQuestion > ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        documents = retrieve_documents(vector_db, query, k=RETRIEVAL_K)
        answer = generate_answer(llm, query, documents, prompt_template)
        print(f"\nAnswer\n{'-' * 70}\n{answer}\n{'-' * 70}")

    print("\nGoodbye!")


if __name__ == "__main__":
    main()
