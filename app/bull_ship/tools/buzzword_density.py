from langchain_core.tools import tool


@tool
def calculate_buzzword_density(text: str) -> float:
    """Calculates the buzzword density of a given text. The density is defined
    as the percentage of words in the text that are considered buzzwords,
    weighted by a factor of 3.5 to emphasize their impact.
    """

    buzzwords = [
        "synergy", "bandwidth", "blocker", "alignment", "scalable", "latency",
        "propagation", "pipeline", "stakeholder", "paradigm", "proactive",
        "synergy", "capacity", "priority", "resource", "synchronization", "infrastructure"
    ]
    words = text.lower().split()
    if not words:
        return 0.0
    hits = sum(1 for w in words if any(bw in w for bw in buzzwords))
    score = round((hits / len(words)) * 100 * 3.5, 1)  # Weighted index
    return min(score, 100.0)
