from os import sep as os_sep
from os.path import isfile

from app.bull_ship.globals import FOLDER_BOFH
from app.bull_ship.rag.endpoints import add as add_to_vector_store
from app.bull_ship.rag.store import get_store_length


_BOFH_FILE = f"{FOLDER_BOFH}{os_sep}bofh.txt"


def check_and_seed_vector_store():
    """Check if the vector store is seeded, and seed it with BOFH text if not."""

    if get_store_length() > 0:
        return
    if not isfile(_BOFH_FILE):
        raise FileNotFoundError(f"BOFH file not found at {_BOFH_FILE}. Please ensure the file exists.")
    with open(_BOFH_FILE, "r", encoding="utf-8") as bofh_file:
        bofh_text = [line.strip() for line in bofh_file.readlines() if line.strip()]
    add_to_vector_store(bofh_text)
    if get_store_length() == 0:
        raise RuntimeError("Failed to seed the vector store with BOFH text. Please check the BOFH file and vector store configuration.")
