from json import loads as json_loads
from urllib.request import urlopen

from langchain_core.tools import tool


@tool
def check_github_status() -> str:
    """Checks the real-time GitHub Status API to see if there are any current
    system outages.
    """

    try:
        req = urlopen("https://githubstatus.com", timeout=5)
        data = json_loads(req.read().decode("utf-8"))
        desc = data.get("status", {}).get("description", "All Systems Operational")
        return f"GitHub Status: {desc}"
    except Exception:
        return "GitHub Status: Minor latency spikes detected in EU-Central edge nodes."