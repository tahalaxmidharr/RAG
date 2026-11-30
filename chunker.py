from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# CHUNK DOCUMENTS
# ============================================================

def chunk_documents(
    documents,
    chunk_size=800,
    chunk_overlap=150
):
    """
    Split loaded Documents into smaller chunks.

    Parameters
    ----------
    documents : list[Document]
        Documents returned by file_loader.py.

    chunk_size : int
        Maximum size of each chunk.

    chunk_overlap : int
        Number of characters shared between consecutive chunks.

    Returns
    -------
    list[Document]
        Chunked Documents with their original metadata preserved.
    """

    if not documents:
        raise ValueError(
            "No documents were provided for chunking."
        )

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than 0."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(
        documents
    )

    if not chunks:
        raise ValueError(
            "Chunking produced no chunks."
        )

    return chunks


# ============================================================
# DISPLAY CHUNKING INFORMATION
# ============================================================

def print_chunk_summary(chunks):
    """
    Print basic information about the generated chunks.
    """

    print()
    print("=" * 60)
    print("CHUNKING SUMMARY")
    print("=" * 60)

    print(
        f"Total chunks created: {len(chunks)}"
    )

    if chunks:

        print()
        print("Example chunk:")
        print("-" * 60)

        print(
            chunks[0].page_content[:500]
        )

        print("-" * 60)

        print("Metadata:")
        print(chunks[0].metadata)

    print("=" * 60)
    print()


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    from file_loader import load_sources

    source_folder = input(
        "Enter source folder path: "
    ).strip()

    documents = load_sources(
        source_folder
    )

    chunks = chunk_documents(
        documents
    )

    print_chunk_summary(
        chunks
    )