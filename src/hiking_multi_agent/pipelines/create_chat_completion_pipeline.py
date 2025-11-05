from langchain_core.runnables.utils import Output

from src.hiking_multi_agent.config.schema import (
    ChatAgentConfig,
    QueryRetrievalConfig,
    VectorDatabaseConfig,
)
from src.hiking_multi_agent.steps import get_chat_response, retrieve_vector_db
from src.hiking_multi_agent.utils import (
    CalculateDistance,
    CalculateTime,
    GetActivitiesAndFeatures,
    GetWeather,
    OutputSchema,
)


def create_chat_completion_pipeline(
    chat_agent_config: ChatAgentConfig,
    vector_db_config: VectorDatabaseConfig,
    query_retrieval_config: QueryRetrievalConfig,
    user_query: str,
) -> Output:
    """Create a chat completion pipeline.

    Args:
        chat_agent_config (ChatAgentConfig): The configuration for the chat agent.
        vector_db_config (VectorDatabaseConfig): The configuration for the vector database.
        query_retrieval_config (QueryRetrievalConfig): The configuration for the query retrieval.
        user_query (str): The user query.

    Returns:
        Output: The chat completion.
    """

    # retrieve the vector database
    vector_store = retrieve_vector_db(vector_db_config=vector_db_config)

    # search the vector database
    found_docs = vector_store.similarity_search_with_score(
        query=user_query,
        k=query_retrieval_config.top_k,
        score_threshold=query_retrieval_config.similarity_threshold,
    )

    # get the chat response
    chat_response = get_chat_response(
        config=chat_agent_config,
        user_query=user_query,
        retrieved_context=found_docs,
        tools=[
            GetActivitiesAndFeatures,
            CalculateDistance,
            CalculateTime,
            GetWeather,
        ],
        response_format=OutputSchema,
    )

    return chat_response
