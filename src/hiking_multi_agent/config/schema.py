from pydantic import BaseModel, Field


class VectorDatabaseConfig(BaseModel):
    """Config for the vector database."""

    doc_path: str = Field(
        default="src/hiking_multi_agent/artifacts/data/alltrails-data.csv",
        description="The path to the document to ingest",
    )
    dense_embedding_model: str = Field(
        default="text-embedding-3-small",
        description="The model to use for the dense embedding",
    )
    sparse_embedding_model: str = Field(
        default="Qdrant/bm25",
        description="The model to use for the sparse embedding",
    )
    retrieval_mode: str = Field(
        default="hybrid",
        description="The retrieval mode to use for the vector database",
    )
    force_recreate: bool = Field(
        default=False,
        description="Whether to force recreate the collection",
    )
    collection_name: str = Field(
        default="hiking_collection",
        description="The name of the collection",
    )
    vector_db_path: str = Field(
        default="src/hiking_multi_agent/artifacts/vector_db",
        description="The path to the vector database",
    )


class QueryRetrievalConfig(BaseModel):
    # save_results: bool = Field(
    #     default=False,
    #     description="Whether to save the results of the query retrieval",
    # )
    # results_save_dir: str = Field(
    #     default="src/hiking_multi_agent/artifacts/results",
    #     description="The directory to save the results of the query retrieval",
    # )
    top_k: int = Field(
        default=5,
        description="The number of results to return from the query retrieval",
    )
    similarity_threshold: float = Field(
        default=0.0,
        description="The similarity threshold to use for the query retrieval",
    )


class ChatAgentConfig(BaseModel):
    system_message_path: str = Field(
        default="src/hiking_multi_agent/artifacts/prompt_templates/general_system_message.txt",
        description="The system message to use for the chat agent",
    )
    model: str = Field(
        default="gpt-4o-mini",
        description="The model to use for the chat agent",
        choices=["gpt-4o-mini", "gpt-4o", "gpt-4o-turbo", "gpt-4o-turbo-preview"],
    )
    temperature: float = Field(
        default=0.0,
        description="The temperature to use for the chat agent",
    )
    max_tokens: int = Field(
        default=100,
        description="The token limit to use for the chat agent",
    )
    stream_usage: bool = Field(
        default=False,
        description="Whether to stream the usage of the chat agent",
    )


class PipelineConfig(BaseModel):
    vector_database: VectorDatabaseConfig
    query_retrieval: QueryRetrievalConfig
    chat_agent: ChatAgentConfig
