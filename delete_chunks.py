def delete_chunks(vector_db, file_paths):
    """
    Delete all chunks associated with the given file paths.

    Parameters:
        vector_db: Chroma vector database object
        file_paths: list of file paths
    """

    for file_path in file_paths:

        source = str(file_path.resolve())

        vector_db.delete(
            where={
                "source": source
            }
        )

        print(f"✓ Deleted chunks for: {file_path}")