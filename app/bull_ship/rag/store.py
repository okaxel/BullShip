from functools import lru_cache

from langchain_chroma import Chroma

from app.bull_ship.rag.embedding import get_embeddings


def get_store_length() -> int:
    """Returns the length of the vector store.

    Returns:
        int: The number of items in the vector store.
    """

    # Accessing the private _collection attribute to get the count
    return get_vector_store()._collection.count()


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Returns a cached instance of Chroma vector store for efficient reuse.

    Returns:
        Chroma: An instance of the Chroma vector store.
    """

    return Chroma(
        collection_name="bofh",
        embedding_function=get_embeddings(),
        persist_directory="./data/bofh",
        collection_metadata={"hnsw:space": "cosine"}
    )