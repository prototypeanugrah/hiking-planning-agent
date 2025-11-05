from pathlib import Path
from typing import List

from langchain_core.documents import Document

from src.hiking_multi_agent.config.schema import (
    QueryRetrievalConfig,
    VectorDatabaseConfig,
)
from src.hiking_multi_agent.steps import retrieve_vector_db
from src.hiking_multi_agent.utils.utils import load_config


def create_vector_retriever_pipeline(
    vector_db_config: VectorDatabaseConfig,
    query_retrieval_config: QueryRetrievalConfig,
    query: str,
) -> List[Document]:
    """Create a vector retriever pipeline.

    Args:
        vector_db_config (VectorDatabaseConfig): The configuration for the vector database.
        query_retrieval_config (QueryRetrievalConfig): The configuration for the query retrieval.
        query (str): The query to search the vector database.

    Returns:
        List[Document]: The documents found in the vector database.
    """

    # retrieve the vector database
    vector_store = retrieve_vector_db(vector_db_config=vector_db_config)

    # search the vector database
    found_docs = vector_store.similarity_search_with_score(
        query=query,
        k=query_retrieval_config.top_k,
        score_threshold=query_retrieval_config.similarity_threshold,
    )

    return found_docs


if __name__ == "__main__":
    print("Starting vector retriever pipeline...")

    # load config
    config_path = "config/config.yaml"
    config = load_config(Path(config_path))

    vector_db_config = config.vector_database
    query_retrieval_config = config.query_retrieval

    query = """What activities can I do in Brooks Falls?"""

    found_docs = create_vector_retriever_pipeline(
        vector_db_config=vector_db_config,
        query_retrieval_config=query_retrieval_config,
        query=query,
    )
    print(found_docs)
    print("Vector retriever pipeline completed successfully")
