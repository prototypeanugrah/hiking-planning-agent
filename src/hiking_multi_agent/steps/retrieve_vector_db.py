from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore

from src.hiking_multi_agent import QDRANT_API_KEY, QDRANT_URL
from src.hiking_multi_agent.config.schema import VectorDatabaseConfig


def retrieve_vector_db(
    vector_db_config: VectorDatabaseConfig,
) -> QdrantVectorStore:
    """Retrieve a vector database.

    Args:
        vector_db_config (VectorDatabaseConfig): The configuration for the vector database.

    Returns:
        QdrantVectorStore: The vector database.
    """

    # create embeddings
    dense_embeddings = OpenAIEmbeddings(
        model=vector_db_config.dense_embedding_model,
    )

    sparse_embeddings = FastEmbedSparse(
        model_name=vector_db_config.sparse_embedding_model
    )

    # Create vector store
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        collection_name=vector_db_config.collection_name,
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
    )

    return vector_store
