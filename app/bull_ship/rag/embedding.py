from functools import lru_cache
from os import sep as os_sep
from os.path import isdir

from langchain_huggingface import HuggingFaceEmbeddings


_MODEL_FOLDER = f".{os_sep}model_cache{os_sep}sentence-transformers_all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Returns a cached instance of HuggingFaceEmbeddings for efficient reuse.

    Returns:
        HuggingFaceEmbeddings: An instance of the HuggingFaceEmbeddings class.

    Note:
        This function uses an LRU (Least Recently Used) cache to store the embeddings instance.
    """

    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                                 model_kwargs={"device": "cpu",
                                               "local_files_only": isdir(_MODEL_FOLDER)},
                                 cache_folder=_MODEL_FOLDER,
                                 encode_kwargs={"normalize_embeddings": True})
