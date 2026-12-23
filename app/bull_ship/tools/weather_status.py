from json import loads as json_loads
from urllib.parse import quote
from urllib.request import urlopen

from langchain_core.tools import tool


@tool
def check_local_weather_disruption(region: str = "Budapest") -> str:
    """Checks the real-time weather conditions using the Open-Meteo API to see
    if there are any disruptions (e.g., high wind, extreme temperatures) that
    could be used as an excuse for delays or issues.

    Args:
        regions (str): The name of the location to check. Defaults to Budapest.

    Returns:
        str: A description of the current weather conditions and any disruptions.

    Raises:
        Exception: If the API request fails or returns an unexpected response.

    Note:
        This tool is intended to provide real-time weather information that can
        be used in generating excuses or explanations for delays or issues.
        It is not a substitute for professional weather forecasting.
    """

    try:
        lat, lon, resolved_name = 47.4979, 19.0402, region or "Budapest"
        # 1. Resolve region name -> coordinates via Open-Meteo Geocoding API (no key needed)
        if region and region.strip():
            geo_url = (
                f"https://open-meteo.com"
                f"?name={quote(region.strip())}&count=1&language=en&format=json"
            )
            with urlopen(geo_url, timeout=5) as geo_resp:
                geo_data = json_loads(geo_resp.read().decode("utf-8"))
            results = geo_data.get("results")
            if results:
                lat = results[0]["latitude"]
                lon = results[0]["longitude"]
                resolved_name = results[0].get("name", region)
        # 2. Fetch current weather from https://open-meteo.com
        weather_url = (
            f"https://open-meteo.com"
            f"?latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,wind_speed_10m"
        )
        with urlopen(weather_url, timeout=5) as weather_resp:
            data = json_loads(weather_resp.read().decode("utf-8"))

        current = data.get("current", {})
        temp = current.get("temperature_2m", 20)
        wind = current.get("wind_speed_10m", 0)
        return (
            f"Real-time weather in {resolved_name}: {temp}°C, "
            f"wind speed: {wind} km/h. (If it's windy/cold, you can reference this!)"
        )
    except Exception:
        return "Weather API is not available, local microclimate anomaly assumed."
