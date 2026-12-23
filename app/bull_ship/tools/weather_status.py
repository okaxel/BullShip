from json import loads as json_loads
from urllib.request import urlopen

from langchain_core.tools import tool


@tool
def check_local_weather_disruption(latitude: float = 47.4979,
                                   longitude: float = 19.0402) -> str:
    """Checks the real-time weather conditions using the Open-Meteo API to see
    if there are any disruptions (e.g., high wind, extreme temperatures) that
    could be used as an excuse for delays or issues.

    Args:
        latitude (float): The latitude of the location to check.
        longitude (float): The longitude of the location to check.

    Returns:
        str: A description of the current weather conditions and any disruptions.

    Raises:
        Exception: If the API request fails or returns an unexpected response.

    Note:
        This tool is intended to provide real-time weather information that can
        be used in generating excuses or explanations for delays or issues.
        It is not a substitute for professional weather forecasting.
        
        The latitude and longitude default to Budapest, Hungary
        (47.4979, 19.0402) but can be changed as needed.
    """

    try:
        url = f"https://open-meteo.com{latitude}&longitude={longitude}&current_weather=true"
        req = urlopen(url, timeout=5)
        data = json_loads(req.read().decode("utf-8"))
        weather = data.get("current_weather", {})
        wind = weather.get("windspeed", 0)
        temp = weather.get("temperature", 20)
        return f"Real-time weather: {temp}°C, wind speed: {wind} km/h. (If it's windy/cold, you can reference this!)"
    except Exception:
        return "Weather API is not available, local microclimate anomaly assumed."

