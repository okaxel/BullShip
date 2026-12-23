from hashlib import sha256
from typing import Any, Dict, List, Optional, Tuple, Union, overload


from app.bull_ship.rag.store import get_vector_store


def _hash_text(text: str) -> str:
    """Generate a hash for the given text.
    
    Args:
        text (str): The input text to hash.
    
    Returns:
        str: The SHA-256 hash of the input text.
    """

    return sha256(text.strip().encode("utf-8")).hexdigest()


@overload
def add(text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Add the given text to the vector store.
    
    Args:
        text (str): The input text to add to the vector store.
        metadata (Optional[Dict[str, Any]]): The metadata for the text.
    
    Returns:
        str: The ID of the added text.
    """
    ...


@overload
def add(text: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """Add the given texts to the vector store.
    
    Args:
        text (List[str]): The input texts to add to the vector store.
        metadata (Optional[List[Dict[str, Any]]]): The metadata for the texts.
    
    Returns:
        List[str]: The IDs of the added texts.
    """
    ...


def add(text: Union[str, List[str]],
        metadata: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None) -> Union[str, List[str]]:
    """Add the given text(s) to the vector store.
    
    Args:
        text (Union[str, List[str]]): The input text(s) to add to the vector store.
        metadata (Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]): The metadata for the text(s).
    
    Returns:
        Union[str, List[str]]: The ID(s) of the added text(s).
    """

    items = text if isinstance(text, list) else [text]
    if not items:
        return [] if isinstance(text, list) else ""
    meta = metadata if isinstance(metadata, list) else [metadata] * len(items)\
           if metadata is not None else [{}] * len(items)
    vector_store = get_vector_store()
    ids = [_hash_text(i) for i in items]
    vector_store.add_texts(items, ids=ids, metadatas=meta)
    return ids if isinstance(text, list) else ids[0]



def search(query: str, k: int = 3, filter_metadata: Optional[Dict[str, Any]] = None,
           min_score: Optional[float] = None) -> List[Tuple[str, float]]:
    """Search the vector store for texts similar to the query.
    
    Args:
        query (str): The input query text.
        k (int): The number of results to return.
        filter_metadata (Optional[Dict[str, Any]]): Metadata to filter the results.
        min_score (Optional[float]): Minimum relevance score to include in results.
    
    Returns:
        List[Tuple[str, float]]: A list of tuples containing the matched texts and their relevance scores.
    """

    query = query.strip()
    if not query:
        return []
    vector_store = get_vector_store()
    results = vector_store.similarity_search_with_relevance_scores(query=query,
                                                                   k=k,
                                                                   filter=filter_metadata)
    if min_score is not None:
        results = [(doc, score) for doc, score in results if score >= min_score]
    return [(doc.page_content, score) for doc, score in results]
