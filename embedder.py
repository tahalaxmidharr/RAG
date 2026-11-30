from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# EMBEDDING MODEL
# ============================================================

def create_embedding_model(model_path):
    """
    Create the local HuggingFace embedding model.

    Parameters
    ----------
    model_path : str | Path
        Path to the locally stored embedding model.

    Returns
    -------
    HuggingFaceEmbeddings
        Initialized embedding model.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Embedding model not found: {model_path}"
        )

    print()
    print("Loading embedding model...")
    print(f"Model path: {model_path.resolve()}")

    embedding_model = HuggingFaceEmbeddings(
        model_name=str(model_path),
        model_kwargs={
            "local_files_only": True
        }
    )

    print("✓ Embedding model loaded.")

    return embedding_model


# ============================================================
# CREATE NEW VECTOR DATABASE
# ============================================================

def create_vector_database(
    chunks,
    vector_db_path,
    embedding_model
):
    """
    Create a NEW Chroma vector database from document chunks.

    This should be used when the vector database does not
    already contain the source material.

    Parameters
    ----------
    chunks : list[Document]
        Documents/chunks to embed and store.

    vector_db_path : str | Path
        Location where the Chroma database will be stored.

    embedding_model : HuggingFaceEmbeddings
        Embedding model to use.

    Returns
    -------
    Chroma
        Created vector database.
    """

    if not chunks:
        raise ValueError(
            "No chunks were provided to create the vector database."
        )

    vector_db_path = Path(vector_db_path)

    vector_db_path.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 60)
    print("CREATING VECTOR DATABASE")
    print("=" * 60)

    print(
        f"Chunks to embed: {len(chunks)}"
    )

    print(
        f"Vector DB location: "
        f"{vector_db_path.resolve()}"
    )

    print()
    print("Creating embeddings...")

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(vector_db_path)
    )

    print("✓ Embeddings created.")
    print("✓ Vector database created.")
    print("=" * 60)
    print()

    return vector_db


# ============================================================
# LOAD EXISTING VECTOR DATABASE
# ============================================================

def load_vector_database(
    vector_db_path,
    embedding_model
):
    """
    Load an existing Chroma vector database.

    Parameters
    ----------
    vector_db_path : str | Path
        Location of the existing Chroma database.

    embedding_model : HuggingFaceEmbeddings
        Embedding model used by the database.

    Returns
    -------
    Chroma
        Loaded vector database.
    """

    vector_db_path = Path(vector_db_path)

    if not vector_db_path.exists():
        raise FileNotFoundError(
            f"Vector database not found: "
            f"{vector_db_path}"
        )

    print()
    print("Loading existing vector database...")
    print(
        f"Location: {vector_db_path.resolve()}"
    )

    vector_db = Chroma(
        persist_directory=str(vector_db_path),
        embedding_function=embedding_model
    )

    print("✓ Vector database loaded.")

    return vector_db


# ============================================================
# ADD TO EXISTING VECTOR DATABASE
# ============================================================

def add_to_vector_database(
    chunks,
    vector_db_path,
    embedding_model
):
    """
    Add new document chunks to an EXISTING Chroma
    vector database.

    The existing vectors are preserved. Only the new
    chunks are embedded and added.

    Parameters
    ----------
    chunks : list[Document]
        New document chunks to add.

    vector_db_path : str | Path
        Location of the existing Chroma database.

    embedding_model : HuggingFaceEmbeddings
        Embedding model to use for the new chunks.

    Returns
    -------
    Chroma
        Updated vector database.
    """

    if not chunks:
        raise ValueError(
            "No chunks were provided to add "
            "to the vector database."
        )

    vector_db_path = Path(vector_db_path)

    if not vector_db_path.exists():
        raise FileNotFoundError(
            f"Vector database not found: "
            f"{vector_db_path}"
        )

    print()
    print("=" * 60)
    print("UPDATING VECTOR DATABASE")
    print("=" * 60)

    print(
        f"New chunks: {len(chunks)}"
    )

    print(
        f"Vector DB location: "
        f"{vector_db_path.resolve()}"
    )

    # --------------------------------------------------------
    # Load existing database
    # --------------------------------------------------------

    print()
    print("Loading existing vector database...")

    vector_db = Chroma(
        persist_directory=str(vector_db_path),
        embedding_function=embedding_model
    )

    print("✓ Existing database loaded.")

    # --------------------------------------------------------
    # Add new documents
    # --------------------------------------------------------

    print()
    print("Creating embeddings for new chunks...")

    vector_db.add_documents(
        documents=chunks
    )

    print("✓ New embeddings created.")
    print("✓ New chunks added to vector database.")

    print("=" * 60)
    print()

    return vector_db