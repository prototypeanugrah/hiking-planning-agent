from pathlib import Path

from src.hiking_multi_agent.pipelines import create_chat_completion_pipeline
from src.hiking_multi_agent.utils.utils import load_config


def main():
    # load config
    config_path = "config/config.yaml"
    config = load_config(Path(config_path))

    vector_db_config = config.vector_database
    query_retrieval_config = config.query_retrieval
    chat_agent_config = config.chat_agent

    # Create vector store
    # create_vector_db_pipeline(config=vector_db_config)

    query = """What activities can I do in Brooks Falls?
        Additionally, what are the features of the trail?
        Can I do camping in the trail?"""

    response = create_chat_completion_pipeline(
        chat_agent_config=chat_agent_config,
        vector_db_config=vector_db_config,
        query_retrieval_config=query_retrieval_config,
        user_query=query,
    )

    # Extract the structured response from additional_kwargs
    if (
        hasattr(response, "additional_kwargs")
        and "parsed" in response.additional_kwargs
    ):
        parsed_response = response.additional_kwargs["parsed"]
        print("\n=== Answer ===")
        print(parsed_response.answer)
        print("\n=== Justification ===")
        print(parsed_response.justification)
    else:
        # Fallback to content if parsed is not available
        print("\n=== Response ===")
        print(response.content)


if __name__ == "__main__":
    main()
