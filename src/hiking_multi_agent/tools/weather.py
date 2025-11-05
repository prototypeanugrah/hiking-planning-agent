from langchain.tools import tool
from langchain_community.utilities.openweathermap import OpenWeatherMapAPIWrapper

from src.hiking_multi_agent import OPENWEATHERMAP_API_KEY


@tool
def get_weather(city: str) -> str:
    """Get the weather for a given city.

    Args:
        city (str): The city to get the weather for.

    Returns:
        str: The weather for the given city.
    """
    weather = OpenWeatherMapAPIWrapper(api_key=OPENWEATHERMAP_API_KEY)
    return weather.run(city)
