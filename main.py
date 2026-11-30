# main_cc.py

from config import (
    EMBEDDING_MODEL_PATH,
    LLM_MODEL,
    TEMPERATURE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVAL_K
)

from ingestor import ingest_sources
from embedder import create_embedding_model, load_vector_database
from retrieval import retrieve_documents, print_retrieved_documents
from generator import create_llm, generate_answer
from prompts import get_prompt


def main():

    print("=" * 70)
    print("                    RAG STUDY ASSISTANT")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Get paths
    # --------------------------------------------------

    source_path = input(
        "\nEnter the path to your study material: "
    ).strip()

    vector_db_path = input(
        "Enter the path for the vector database: "
    ).strip()

    # --------------------------------------------------
    # 2. Create or load vector database
    # --------------------------------------------------

    print("\nChoose an option:")
    print("1. Create a new vector database")
    print("2. Load an existing vector database")

    choice = input("\nEnter choice (1/2): ").strip()

    if choice == "1":

        vector_db = ingest_sources(
            source_path=source_path,
            vector_db_path=vector_db_path,
            embedding_model_path=EMBEDDING_MODEL_PATH,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

    elif choice == "2":

        print("\nLoading embedding model...")

        embedding_model = create_embedding_model(
            EMBEDDING_MODEL_PATH
        )

        vector_db = load_vector_database(
            vector_db_path=vector_db_path,
            embedding_model=embedding_model
        )

        print("✓ Vector database loaded.")

    else:
        print("Invalid choice.")
        return

    # --------------------------------------------------
    # 3. Create LLM
    # --------------------------------------------------

    print("\nLoading language model...")

    llm = create_llm(
        model_name=LLM_MODEL,
        temperature=TEMPERATURE
    )

    prompt_template = get_prompt()

    print("✓ RAG system ready.")

    # --------------------------------------------------
    # 4. Question-answering loop
    # --------------------------------------------------

    print("\nType 'exit' or 'quit' to close.")

    while True:

        query = input("\nQuestion > ").strip()

        if query.lower() in {"exit", "quit"}:
            print("\nGoodbye!")
            break

        if not query:
            continue

        # Retrieve relevant chunks
        print("\nSearching study material...")

        documents = retrieve_documents(
            vector_db=vector_db,
            query=query,
            k=RETRIEVAL_K
        )

        # Generate answer
        answer = generate_answer(
            llm=llm,
            query=query,
            documents=documents,
            prompt_template=prompt_template
        )

        print("\nAnswer")
        print("-" * 70)
        print(answer)
        print("-" * 70)


if __name__ == "__main__":
    main()