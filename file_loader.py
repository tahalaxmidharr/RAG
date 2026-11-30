from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


# ============================================================
# SUPPORTED FILE TYPES
# ============================================================

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
}


# ============================================================
# FIND FILES
# ============================================================

def get_source_files(source_path):
    """
    Find all supported files inside the source directory
    and its subdirectories.

    Parameters
    ----------
    source_path : str | Path
        Path to the source directory.

    Returns
    -------
    list[Path]
        List of supported source files.
    """

    source_path = Path(source_path)

    if not source_path.exists():
        raise FileNotFoundError(
            f"Source directory does not exist: {source_path}"
        )

    if not source_path.is_dir():
        raise NotADirectoryError(
            f"Source path is not a directory: {source_path}"
        )

    files = []

    for file_path in source_path.rglob("*"):

        if (
            file_path.is_file()
            and file_path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        ):
            files.append(file_path)

    return sorted(files)


# ============================================================
# LOAD TXT FILE
# ============================================================

def _load_txt(file_path):
    """
    Read a TXT file and return its contents as a Document.
    """

    try:

        text = file_path.read_text(
            encoding="utf-8"
        )

    except UnicodeDecodeError:

        # Fallback for TXT files that are not UTF-8
        text = file_path.read_text(
            encoding="utf-8-sig"
        )

    if not text.strip():
        return []

    document = Document(
        page_content=text.strip(),
        metadata={
            "source": str(file_path.resolve()),
            "file_name": file_path.name,
            "file_type": "txt",
        }
    )

    return [document]


# ============================================================
# LOAD PDF FILE
# ============================================================

def _load_pdf(file_path):
    """
    Read a PDF file.

    Each readable page becomes a separate Document.

    Metadata contains:
        - source
        - file_name
        - file_type
        - page
    """

    documents = []

    reader = PdfReader(str(file_path))

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:

            text = page.extract_text()

        except Exception as e:

            print(
                f"[WARNING] Could not extract "
                f"page {page_number} from "
                f"{file_path.name}: {e}"
            )

            continue

        if not text or not text.strip():
            continue

        document = Document(
            page_content=text.strip(),
            metadata={
                "source": str(file_path.resolve()),
                "file_name": file_path.name,
                "file_type": "pdf",
                "page": page_number,
            }
        )

        documents.append(document)

    return documents


# ============================================================
# LOAD ONE FILE
# ============================================================

def load_file(file_path):
    """
    Load one supported file.

    Parameters
    ----------
    file_path : str | Path
        Path to the file.

    Returns
    -------
    list[Document]
        Documents extracted from the file.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File does not exist: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        return _load_pdf(file_path)

    if extension == ".txt":

        return _load_txt(file_path)

    raise ValueError(
        f"Unsupported file type: {extension}"
    )


# ============================================================
# LOAD ALL SOURCE FILES
# ============================================================

def load_sources(source_path):
    """
    Load all supported files from a source directory.

    Parameters
    ----------
    source_path : str | Path
        Path to the source directory.

    Returns
    -------
    list[Document]
        All extracted documents.
    """

    files = get_source_files(source_path)

    if not files:
        raise FileNotFoundError(
            f"No supported files found inside: "
            f"{source_path}"
        )

    documents = []

    print()
    print("=" * 60)
    print("SOURCE FILE LOADING")
    print("=" * 60)

    print(f"Source directory: {Path(source_path).resolve()}")
    print(f"Files found: {len(files)}")
    print()

    for file_path in files:

        try:

            loaded_documents = load_file(
                file_path
            )

            documents.extend(
                loaded_documents
            )

            print(
                f"[OK] {file_path.name} "
                f"→ {len(loaded_documents)} document(s)"
            )

        except Exception as e:

            print(
                f"[ERROR] {file_path.name} "
                f"could not be loaded"
            )

            print(
                f"        Reason: {e}"
            )

    print()
    print("-" * 60)
    print(
        f"Total documents created: {len(documents)}"
    )
    print("=" * 60)
    print()

    if not documents:
        raise ValueError(
            "No readable content was found "
            "in the source files."
        )

    return documents


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    source_folder = input(
        "Enter source folder path: "
    ).strip()

    documents = load_sources(
        source_folder
    )

    print("\nFirst loaded document:")
    print("-" * 60)
    print(documents[0].page_content[:1000])
    print("-" * 60)

    print("\nMetadata:")
    print(documents[0].metadata)