import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384

LLM_MODEL = "nvidia/nemotron-3.5-super-vl:free"
LLM_BASE_URL = "https://openrouter.ai/api/v1"

QDRANT_PATH = "./qdrant_data"
COLLECTION_NAME = "course_docs"
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
TOP_K = 5
