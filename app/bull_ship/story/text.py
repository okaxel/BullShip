from functools import lru_cache
from json import load as json_load
from os import sep as os_sep
from random import sample
from typing import Dict, List

from langchain_core.prompts import ChatPromptTemplate

from app.bull_ship.globals import FOLDER_STORY, STORY_CATEGORIES


@lru_cache(maxsize=1)
def get_words() -> Dict[str, List[str]]:
    """Get words from the data directory and cache the result.

    Returns:
        Dict[str, List[str]]: A dictionary with categories as keys and lists of words as values.
    """

    words: Dict[str, List[str]] = {category: [] for category in STORY_CATEGORIES}
    for category in STORY_CATEGORIES:
        try:
            with open(f"{FOLDER_STORY}{os_sep}{category}.json", "r") as f:
                words[category] = json_load(f)
        except FileNotFoundError:
            print(f"File not found: {FOLDER_STORY}{os_sep}{category}.json")
            return {}
    return words


def is_dataset_healthy() -> bool:
    """Check if the dataset is healthy by verifying that each category has words.

    Returns:
        bool: True if the dataset is healthy, False otherwise.
    """

    words = get_words()
    if len(words) != len(STORY_CATEGORIES):
        return False
    for category in STORY_CATEGORIES:
        if not words[category]:
            return False
        if len(words[category]) == 0:
            return False
    return True


def select_random_words() -> List[str]:
    """Selects one random word from each category in a random order.
    
    Returns:
        List[str]: A list of randomly selected words, one from each category.
    """

    if not is_dataset_healthy():
        return ['BullShip', 'story', 'unhealthy']
    order = sample(STORY_CATEGORIES, len(STORY_CATEGORIES))
    words = get_words()
    return [sample(words[category], 1)[0] for category in order]


def write_prompt(random_words: List[str]) -> ChatPromptTemplate:
    """Creates a ChatPromptTemplate for generating a story based on random words.

    Returns:
        ChatPromptTemplate: A prompt template for story generation.
    """

    return ChatPromptTemplate.from_messages([
        ("system", "You are a witty comedy writer crafting short, dry, relatable "
         "stories to brighten the day of an exhausted IT helpdesk specialist. "
         "Keep stories between 100 and 150 words. Naturally weave the requested "
         "words into the plot without forcing them or using cheesy corporate clichés."),
        ("user", "Write a funny helpdesk story using these three words: "
         f"{random_words[0]}, {random_words[1]}, and {random_words[2]}.")
        ])
