"""Local web interface for the RAG study assistant."""

from pathlib import Path

import streamlit as st

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_PATH,
    LLM_MODEL,
    RETRIEVAL_K,
    TEMPERATURE,
)


st.set_page_config(page_title="RAG Study Assistant", page_icon="📚", layout="wide")


def clean_path(value):
    """Remove surrounding spaces or quote marks pasted with a path."""
    return value.strip().strip('"').strip("'")


def list_note_files(folder):
    from file_loader import get_source_files

    folder = Path(clean_path(folder))
    if not folder.is_dir():
        return None
    return get_source_files(folder)


def show_chunks(chunks, title="Document chunks"):
    st.subheader(title)
    if not chunks:
        st.info("No chunks to display yet.")
        return

    st.caption(f"{len(chunks)} chunk(s)")
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.metadata or {}
        source = metadata.get("file_name", metadata.get("source", "Source unknown"))
        with st.expander(f"Chunk {index} · {source}"):
            st.write(chunk.page_content)
            if "page" in metadata:
                st.caption(f"Page {metadata['page']}")


def ingest(source_path, vector_db_path):
    from chunker import chunk_documents
    from embedder import create_embedding_model, create_vector_database
    from file_loader import load_sources

    source_path = clean_path(source_path)
    vector_db_path = clean_path(vector_db_path)
    progress = st.progress(0, text="Starting ingestion…")
    status = st.status("Preparing your notes", expanded=True)

    try:
        status.write("Reading supported PDF and TXT files…")
        documents = load_sources(source_path)
        progress.progress(20, text=f"Read {len(documents)} document page(s)")

        status.write("Splitting notes into searchable chunks…")
        chunks = chunk_documents(
            documents,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        progress.progress(40, text=f"Created {len(chunks)} chunks")

        status.write("Loading the local embedding model…")
        embedding_model = create_embedding_model(EMBEDDING_MODEL_PATH)
        progress.progress(65, text="Embedding model ready")

        status.write("Creating and saving the vector database…")
        vector_db = create_vector_database(
            chunks=chunks,
            vector_db_path=vector_db_path,
            embedding_model=embedding_model,
        )

        st.session_state.vector_db = vector_db
        st.session_state.chunks = chunks
        st.session_state.material_sources = sorted(
            {chunk.metadata.get("source", "") for chunk in chunks if chunk.metadata}
        )
        st.session_state.db_path = str(Path(vector_db_path).resolve())
        st.session_state.retrieved_chunks = []
        st.session_state.answer = ""
        progress.progress(100, text="Ingestion complete")
        status.update(label="Ingestion complete", state="complete", expanded=False)
        st.success(f"Saved {len(chunks)} chunks to `{st.session_state.db_path}`.")
    except Exception as error:
        status.update(label="Ingestion failed", state="error", expanded=True)
        st.error(str(error))


def load_existing(vector_db_path):
    from embedder import create_embedding_model, load_vector_database

    vector_db_path = clean_path(vector_db_path)
    status = st.status("Loading the existing database…", expanded=True)
    try:
        status.write("Loading the local embedding model…")
        embedding_model = create_embedding_model(EMBEDDING_MODEL_PATH)
        vector_db = load_vector_database(vector_db_path, embedding_model)
        st.session_state.vector_db = vector_db
        st.session_state.chunks = []
        st.session_state.material_sources = []
        st.session_state.db_path = str(Path(vector_db_path).resolve())
        st.session_state.retrieved_chunks = []
        st.session_state.answer = ""
        status.update(label="Database loaded", state="complete", expanded=False)
        st.success(f"Loaded database from `{st.session_state.db_path}`.")
    except Exception as error:
        status.update(label="Could not load database", state="error", expanded=True)
        st.error(str(error))


def add_material(material_path):
    from chunker import chunk_documents
    from file_loader import SUPPORTED_EXTENSIONS, load_file, load_sources

    material_path = Path(clean_path(material_path))
    status = st.status("Adding material to the database…", expanded=True)
    progress = st.progress(0, text="Starting…")

    try:
        if not material_path.exists():
            raise FileNotFoundError(f"Material path does not exist: {material_path}")

        status.write("Reading the selected PDF, TXT file, or folder…")
        if material_path.is_dir():
            documents = load_sources(material_path)
            source_files = list_note_files(material_path) or []
        elif material_path.is_file():
            if material_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                raise ValueError(f"Unsupported file type. Choose a file ending in {supported}.")
            documents = load_file(material_path)
            source_files = [material_path]
        else:
            raise ValueError("Choose a PDF/TXT file or a folder of PDF/TXT files.")

        progress.progress(25, text=f"Read {len(documents)} document page(s)")
        status.write("Splitting the new material into searchable chunks…")
        chunks = chunk_documents(
            documents,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        progress.progress(50, text=f"Created {len(chunks)} chunks")

        status.write("Adding new chunks to the active vector database…")
        st.session_state.vector_db.add_documents(chunks)
        progress.progress(100, text="Material added")
        st.session_state.chunks = st.session_state.get("chunks", []) + chunks
        old_sources = st.session_state.get("material_sources", [])
        added_sources = [str(path.resolve()) for path in source_files]
        st.session_state.material_sources = sorted(set(old_sources + added_sources))
        st.session_state.retrieved_chunks = []
        st.session_state.answer = ""
        status.update(label="Material added", state="complete", expanded=False)
        st.success(f"Added {len(chunks)} chunk(s) from `{material_path}`.")
    except Exception as error:
        status.update(label="Could not add material", state="error", expanded=True)
        st.error(str(error))


def ask_question(query):
    from generator import create_llm, generate_answer
    from prompts import get_prompt
    from retrieval import retrieve_documents

    try:
        matches = retrieve_documents(
            st.session_state.vector_db,
            query,
            k=RETRIEVAL_K,
        )
        st.session_state.retrieved_chunks = matches
        llm = create_llm(LLM_MODEL, temperature=TEMPERATURE)
        st.session_state.answer = generate_answer(
            llm,
            query,
            matches,
            get_prompt(),
        )
    except Exception as error:
        st.session_state.answer = ""
        st.error(
            "Could not get an answer from Ollama. Check that Ollama is running "
            f"and that `{LLM_MODEL}` is installed. Details: {error}"
        )


st.title("📚 RAG Study Assistant")
st.write("Build a searchable database from your notes, then ask questions about them.")

with st.container(border=True):
    st.subheader("1. Notes and vector database")
    mode = st.radio(
        "Choose what to do",
        ["Create a new database", "Load an existing database"],
        horizontal=True,
    )
    left, right = st.columns(2)
    with left:
        source_path = st.text_input("Notes folder path", value="notes")
    with right:
        vector_db_path = st.text_input("Vector database path", value="vector_db")

    st.markdown("**What’s inside the notes folder?**")
    try:
        note_files = list_note_files(source_path)
        if note_files is None:
            st.caption("Enter an existing folder path to see its PDF and TXT files.")
        elif note_files:
            st.caption(f"Found {len(note_files)} supported file(s):")
            for note_file in note_files:
                try:
                    display_path = note_file.relative_to(Path(clean_path(source_path)))
                except ValueError:
                    display_path = note_file.name
                st.write(f"📄 `{display_path}`")
        else:
            st.caption("No PDF or TXT files found in this folder.")
    except Exception as error:
        st.caption(f"Could not list this folder: {error}")

    if mode == "Create a new database":
        if st.button("Start ingestion", type="primary"):
            if not source_path.strip() or not vector_db_path.strip():
                st.error("Enter both the notes folder and database paths.")
            else:
                ingest(source_path.strip(), vector_db_path.strip())
    elif st.button("Load database", type="primary"):
        if not vector_db_path.strip():
            st.error("Enter the vector database path.")
        else:
            load_existing(vector_db_path.strip())

active_db = st.session_state.get("db_path")
if active_db:
    st.caption(f"Active database: `{active_db}`")
    with st.container(border=True):
        st.subheader("Add material")
        st.caption("Add one PDF/TXT file or a folder containing PDF/TXT files to the active database.")
        with st.form("add_material_form"):
            material_path = st.text_input(
                "Path to the new file or folder",
                placeholder=r"D:\Study\new_notes.pdf",
            )
            add_clicked = st.form_submit_button("Add material")
        if add_clicked:
            if not material_path.strip():
                st.warning("Enter a path to a PDF/TXT file or folder.")
            else:
                add_material(material_path)

    if st.session_state.get("material_sources"):
        with st.expander("Materials in the active database"):
            for source in st.session_state.material_sources:
                st.write(f"📄 `{source}`")

question_col, process_col = st.columns([3, 2])
with question_col:
    st.subheader("2. Ask a question")
    with st.form("question_form"):
        question = st.text_input("Your question", placeholder="What do my notes say about…?")
        ask = st.form_submit_button("Send question", type="primary")
    if ask:
        if not question.strip():
            st.warning("Type a question first.")
        elif not st.session_state.get("vector_db"):
            st.warning("Create or load a vector database first.")
        else:
            with st.spinner("Searching your notes and asking the language model…"):
                ask_question(question.strip())

    if st.session_state.get("answer"):
        st.subheader("Answer")
        st.markdown(st.session_state.answer)

with process_col:
    st.subheader("3. Process")
    st.info(
        "Ingestion steps: read PDF/TXT files → split into chunks → create embeddings "
        "→ save to Chroma. During a question: retrieve the closest chunks → ask Ollama."
    )

if st.session_state.get("retrieved_chunks"):
    show_chunks(st.session_state.retrieved_chunks, "Chunks used for the latest answer")

if st.session_state.get("chunks"):
    show_chunks(st.session_state.chunks, "All chunks extracted during ingestion")
elif active_db:
    st.caption("Chunks are shown when retrieved by a question. The existing database was loaded without rebuilding them.")
