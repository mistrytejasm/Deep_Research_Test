import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # API Keys
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

    # Ollama Configuration
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b-instruct-q4_K_M")

    # Database Configuration
    CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/vector_db")
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

    # Agent Configuration
    MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "5"))
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.8"))
    MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "10"))

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


config = Config()
