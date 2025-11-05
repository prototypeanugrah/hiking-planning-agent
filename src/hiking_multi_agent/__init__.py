from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

load_dotenv()

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S",
# )

LOGGER = logging.getLogger(__name__)

# Qdrant
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Tavil
TAVIL_API_KEY = os.getenv("TAVIL_API_KEY")

# OpenWeatherMap
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")

__all__ = [
    "LOGGER",
    "QDRANT_API_KEY",
    "QDRANT_URL",
    "OPENAI_API_KEY",
    "TAVIL_API_KEY",
    "OPENWEATHERMAP_API_KEY",
]
