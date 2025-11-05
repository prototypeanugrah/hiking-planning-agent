import csv
import json

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode

from src.hiking_multi_agent import QDRANT_API_KEY, QDRANT_URL
from src.hiking_multi_agent.config.schema import VectorDatabaseConfig


def create_vector_db_pipeline(
    config: VectorDatabaseConfig,
) -> QdrantVectorStore:
    """Create a vector database.

    Args:
        config (VectorDatabaseConfig): The configuration for the vector database.

    Returns:
        QdrantVectorStore: The vector database.
    """
    # create embeddings
    dense_embeddings = OpenAIEmbeddings(model=config.dense_embedding_model)
    sparse_embeddings = FastEmbedSparse(model_name=config.sparse_embedding_model)

    # open the csv file and add each row as a document to the vector store
    with open(config.doc_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        documents = [
            Document(
                page_content=json.dumps(row),
                metadata={"name": row["name"]},
            )
            for row in reader
        ]

    print(f"Loaded {len(documents)} documents from {config.doc_path}")

    # Create vector store with force_recreate to avoid conflicts with existing collections
    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        collection_name=config.collection_name,
        # path=config.vector_db_path,
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        retrieval_mode=RetrievalMode.HYBRID,
        force_recreate=config.force_recreate,
    )

    print("Vector store created successfully")

    return vector_store


if __name__ == "__main__":
    print("Starting vector database pipeline...")

    query = """What activities can I do in Brooks Falls? 
        Additionally, what are the features of the trail?
        Can I do camping in the trail?"""

    vector_store = create_vector_db_pipeline()
    print("Vector database pipeline completed successfully")
