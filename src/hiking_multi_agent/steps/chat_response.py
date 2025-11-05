import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.runnables.utils import Output
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.hiking_multi_agent.config.schema import ChatAgentConfig
from src.hiking_multi_agent.utils.utils import load_text

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"


def get_chat_response(
    config: ChatAgentConfig,
    user_query: str,
    retrieved_context: List[Document],
    tools: List[BaseModel] = None,
    response_format: BaseModel = None,
) -> Output:
    """Get a chat response from the chat agent.

    Args:
        config (ChatAgentConfig): The configuration for the chat agent.
        user_query (str): The user query.
        retrieved_context (List[Document]): The retrieved context.
        tools (List[BaseModel]): The tools to use for the chat agent.
        response_format (BaseModel): The response format to use for the chat agent.

    Returns:
        Output: The chat response.
    """
    system_message = load_text(Path(config.system_message_path))

    user_message = {
        "User Query": user_query,
        "Retrieved Context": retrieved_context,
    }

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": str(user_message)},
    ]

    llm = ChatOpenAI(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        stream_usage=config.stream_usage,
    )

    if tools:
        llm_with_tools = llm.bind_tools(
            tools,
            response_format=response_format,
            strict=True,
        )
        response = llm_with_tools.invoke(messages)
    else:
        response = llm.invoke(messages)

    return response


# EXAMPLES:

#         1. Example 1:
#         User Query: What activities can I do in Brooks Falls?
#         Retrieved Context: [Document(metadata={'name': 'Brooks Falls', '_id': '814494f136dd4dbe83e4e8f221b96f03', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10347459", "name": "Brooks Falls", "area_name": "Katmai National Park", "city_name": "King Salmon", "state_name": "Alaska", "country_name": "United States", "_geoloc": "{\'lat\': 58.55986, \'lng\': -155.77752}", "popularity": "2.4937", "length": "4667.086", "elevation_gain": "63.7032", "difficulty_rating": "1", "route_type": "out and back", "visitor_usage": "2", "avg_rating": "4.5", "num_reviews": "4", "features": "[\'forest\', \'river\', \'views\', \'waterfall\', \'wildlife\']", "activities": "[\'hiking\', \'walking\']", "units": "i"}'), Document(metadata={'name': 'Canon Brook Trail', '_id': '0d2790fb5ff444c68a5f1fbd6f606191', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10005044", "name": "Canon Brook Trail", "area_name": "Acadia National Park", "city_name": "Bar Harbor", "state_name": "Maine", "country_name": "United States", "_geoloc": "{\'lat\': 44.34816, \'lng\': -68.20218}", "popularity": "8.1715", "length": "5954.558", "elevation_gain": "292.9128", "difficulty_rating": "3", "route_type": "out and back", "visitor_usage": "1", "avg_rating": "4.5", "num_reviews": "24", "features": "[\'dogs-leash\', \'forest\', \'views\', \'waterfall\', \'wild-flowers\', \'wildlife\']", "activities": "[\'birding\', \'hiking\', \'nature-trips\', \'walking\']", "units": "i"}'), Document(metadata={'name': 'Duck Brook Trail', '_id': '718923a6e7894abc85ede7bfef2f8ed2', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10477761", "name": "Duck Brook Trail", "area_name": "Acadia National Park", "city_name": "Bar Harbor", "state_name": "Maine", "country_name": "United States", "_geoloc": "{\'lat\': 44.39491, \'lng\': -68.22357}", "popularity": "3.3997", "length": "3218.68", "elevation_gain": "57.912", "difficulty_rating": "1", "route_type": "out and back", "visitor_usage": "1", "avg_rating": "4", "num_reviews": "11", "features": "[\'forest\', \'historic-site\', \'kids\', \'views\', \'waterfall\', \'wildlife\']", "activities": "[\'hiking\', \'trail-running\']", "units": "i"}'), Document(metadata={'name': 'Cannon Brook, Cadillac South Ridge and Ladder Trail', '_id': '702e0a499d4c4030a4f4eb67fb72059f', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10319881", "name": "Cannon Brook, Cadillac South Ridge and Ladder Trail", "area_name": "Acadia National Park", "city_name": "Bar Harbor", "state_name": "Maine", "country_name": "United States", "_geoloc": "{\'lat\': 44.35166, \'lng\': -68.20437}", "popularity": "6.4841", "length": "7402.964", "elevation_gain": "496.824", "difficulty_rating": "3", "route_type": "loop", "visitor_usage": "2", "avg_rating": "5", "num_reviews": "22", "features": "[\'forest\', \'views\', \'wild-flowers\']", "activities": "[\'birding\', \'hiking\', \'nature-trips\', \'trail-running\', \'walking\']", "units": "i"}')]
#         Response: You can do hiking and walking activities in Brooks Falls.

#         2. Example 2:
#         User Query: What activities can I do in Brooks Falls? What are the features of the trail?
#         Retrieved Context: [Document(metadata={'name': 'Brooks Falls', '_id': '814494f136dd4dbe83e4e8f221b96f03', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10347459", "name": "Brooks Falls", "area_name": "Katmai National Park", "city_name": "King Salmon", "state_name": "Alaska", "country_name": "United States", "_geoloc": "{\'lat\': 58.55986, \'lng\': -155.77752}", "popularity": "2.4937", "length": "4667.086", "elevation_gain": "63.7032", "difficulty_rating": "1", "route_type": "out and back", "visitor_usage": "2", "avg_rating": "4.5", "num_reviews": "4", "features": "[\'forest\', \'river\', \'views\', \'waterfall\', \'wildlife\']", "activities": "[\'hiking\', \'walking\']", "units": "i"}'), Document(metadata={'name': 'Canon Brook Trail', '_id': '0d2790fb5ff444c68a5f1fbd6f606191', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10005044", "name": "Canon Brook Trail", "area_name": "Acadia National Park", "city_name": "Bar Harbor", "state_name": "Maine", "country_name": "United States", "_geoloc": "{\'lat\': 44.34816, \'lng\': -68.20218}", "popularity": "8.1715", "length": "5954.558", "elevation_gain": "292.9128", "difficulty_rating": "3", "route_type": "out and back", "visitor_usage": "1", "avg_rating": "4.5", "num_reviews": "24", "features": "[\'dogs-leash\', \'forest\', \'views\', \'waterfall\', \'wild-flowers\', \'wildlife\']", "activities": "[\'birding\', \'hiking\', \'nature-trips\', \'walking\']", "units": "i"}'), Document(metadata={'name': 'Duck Brook Trail', '_id': '718923a6e7894abc85ede7bfef2f8ed2', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10477761", "name": "Duck Brook Trail", "area_name": "Acadia National Park", "city_name": "Bar Harbor", "state_name": "Maine", "country_name": "United States", "_geoloc": "{\'lat\': 44.39491, \'lng\': -68.22357}", "popularity": "3.3997", "length": "3218.68", "elevation_gain": "57.912", "difficulty_rating": "1", "route_type": "out and back", "visitor_usage": "1", "avg_rating": "4", "num_reviews": "11", "features": "[\'forest\', \'historic-site\', \'kids\', \'views\', \'waterfall\', \'wildlife\']", "activities": "[\'hiking\', \'trail-running\']", "units": "i"}'), Document(metadata={'name': 'Cannon Brook, Cadillac South Ridge and Ladder Trail', '_id': '702e0a499d4c4030a4f4eb67fb72059f', '_collection_name': 'hiking_collection'}, page_content='{"trail_id": "10319881", "name": "Cannon Brook, Cadillac South Ridge and Ladder Trail", "area_name": "Acadia National Park", "city_name": "Bar Harbor", "state_name": "Maine", "country_name": "United States", "_geoloc": "{\'lat\': 44.35166, \'lng\': -68.20437}", "popularity": "6.4841", "length": "7402.964", "elevation_gain": "496.824", "difficulty_rating": "3", "route_type": "loop", "visitor_usage": "2", "avg_rating": "5", "num_reviews": "22", "features": "[\'forest\', \'views\', \'wild-flowers\']", "activities": "[\'birding\', \'hiking\', \'nature-trips\', \'trail-running\', \'walking\']", "units": "i"}')]
#         Response:
#         * You can do hiking and walking activities in Brooks Falls.
#         * The features of the trail are: forest, river, views, waterfall, wildlife.
