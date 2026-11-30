# ingestor.py

from pathlib import Path

from file_loader import load_sources
from chunker import chunk_documents
from embedder import create_embedding_model, create_vector_database


def ingest_sources(
    source_path,
    vector_db_path,
    embedding_model_path,
    chunk_size=800,
    chunk_overlap=150
):
    """
    Load source files, split them into chunks, create embeddings,
    and store the chunks in a Chroma vector database.

    Args:
        source_path: Folder containing study material.
        vector_db_path: Folder where the vector database will be stored.
        embedding_model_path: Local path to the embedding model.
        chunk_size: Maximum size of each chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Chroma vector database.
    """

    # Convert paths to Path objects
    source_path = Path(source_path)
    vector_db_path = Path(vector_db_path)
    embedding_model_path = Path(embedding_model_path)

    # Validate paths
    if not source_path.exists():
        raise FileNotFoundError(
            f"Source path does not exist: {source_path}"
        )

    if not source_path.is_dir():
        raise NotADirectoryError(
            f"Source path is not a directory: {source_path}"
        )

    if not embedding_model_path.exists():
        raise FileNotFoundError(
            f"Embedding model path does not exist: {embedding_model_path}"
        )

    # --------------------------------------------------
    # STEP 1: Load files
    # --------------------------------------------------

    print("\n[1/3] Loading source files...")

    documents = load_sources(source_path)

    if not documents:
        raise ValueError(
            "No readable documents were found in the source folder."
        )

    print(f"Loaded {len(documents)} documents/pages.")

    # --------------------------------------------------
    # STEP 2: Create chunks
    # --------------------------------------------------

    print("\n[2/3] Creating chunks...")

    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not chunks:
        raise ValueError("No chunks were created.")

    print(f"Created {len(chunks)} chunks.")

    # --------------------------------------------------
    # STEP 3: Create embeddings + vector database
    # --------------------------------------------------

    print("\n[3/3] Creating vector database...")

    embedding_model = create_embedding_model(
        embedding_model_path
    )

    vector_db = create_vector_database(
        chunks=chunks,
        vector_db_path=vector_db_path,
        embedding_model=embedding_model
    )

    print("\n✓ Ingestion completed successfully.")

    return vector_db