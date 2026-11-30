# retrieval.py

def retrieve_documents(vector_db, query, k=5):
    """
    Retrieve the most relevant documents from the vector database.

    Args:
        vector_db: Chroma vector database.
        query: User's question.
        k: Number of relevant chunks to retrieve.

    Returns:
        List of relevant LangChain Document objects.
    """

    if vector_db is None:
        raise ValueError("Vector database cannot be None.")

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than 0.")

    retriever = vector_db.as_retriever(
        search_kwargs={"k": k}
    )

    documents = retriever.invoke(query)

    return documents


def print_retrieved_documents(documents):
    """
    Print retrieved documents for debugging.
    """

    if not documents:
        print("No documents retrieved.")
        return

    print("\n" + "=" * 70)
    print("RETRIEVED DOCUMENTS")
    print("=" * 70)

    for i, document in enumerate(documents, start=1):
        print(f"\n--- Document {i} ---")

        print("Source:", document.metadata.get("source", "Unknown"))
        print("File:", document.metadata.get("file_name", "Unknown"))

        if "page" in document.metadata:
            print("Page:", document.metadata["page"])

        print("\nContent:")
        print(document.page_content)

    print("\n" + "=" * 70)