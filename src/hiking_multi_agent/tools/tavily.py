from langchain.tools import tool
from tavily import TavilyClient

from src.hiking_multi_agent import TAVIL_API_KEY


@tool
def search_tavily(query: str) -> str:
    """Search the Tavily API for the given query.

    Args:
        query (str): The query to search the Tavily API for.

    Returns:
        str: The results of the search.
    """

    client = TavilyClient(api_key=TAVIL_API_KEY)

    results = client.search(query=query, max_results=10)
    return results
