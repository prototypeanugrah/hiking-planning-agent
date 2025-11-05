from pathlib import Path

import yaml

from src.hiking_multi_agent import LOGGER
from src.hiking_multi_agent.config import PipelineConfig


def load_config(config_path: Path) -> PipelineConfig:
    """Load the config from the given path.

    Args:
        config_path (Path): The path to the config file.

    Returns:
        PipelineConfig: The config object.
    """
    with open(config_path, "r") as f:
        content = yaml.safe_load(f)
        LOGGER.debug("Config loaded successfully: %(content)s", {"content": content})
        return PipelineConfig(**content)


def load_text(file_path: Path) -> str:
    """Load the text from the given path.

    Args:
        file_path (Path): The path to the text file.

    Returns:
        str: The text from the file.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
        LOGGER.debug("Text loaded successfully: %(text)s", {"text": text})
        return text
