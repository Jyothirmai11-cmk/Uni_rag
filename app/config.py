# rag_fastapi/app/config.py
import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()

class Settings(BaseSettings): # type: ignore # type: ignore
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    CHROMA_PATH: str = os.getenv("CHROMA_PATH", "./chroma")
    DATA_PATH: str = os.getenv("DATA_PATH", "./data")
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    VECTOR_COLLECTION: str = "documents"
    EMBEDDING_BATCH_SIZE: int = 32
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 150
    TOP_K: int = 5
    LLM_MODEL: str = "openai/gpt-oss-20b"
    LLM_TIMEOUT: int = 60
    LLM_RETRIES: int = 2
    ELEVENLABS_API_KEY: str = os.getenv("ELEVENLABS_API_KEY", "")
    # Optional legacy fields (kept for backwards compatibility)
    ELEVENLABS_VOICE_ID: str = os.getenv("ELEVENLABS_VOICE_ID", "")
    ELEVENLABS_AGENT_ID: str = os.getenv("ELEVENLABS_AGENT_ID", "")
    class Config:
        env_file = ".env"

settings = Settings()