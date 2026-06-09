from langchain_core.tools import tool
from pydantic import BaseModel, Field


@tool('get_weather')
def get_weather(city: str) -> str:
    """Mock function to get weather information for a location.
    Args:
        city (str): The city to get the weather for.

    Returns:
        str: A string describing the weather in the city.
    """
    return f"The current weather in {city} is sunny with a high of 25°C."
