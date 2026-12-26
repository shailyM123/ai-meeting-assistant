"""Application configuration and default constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEMP_AUDIO_DIR = BASE_DIR / "data" / "audio"
CHROMA_PERSIST_DIR = BASE_DIR / "data" / "chroma_db"

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
]
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

WHISPER_MODELS = ["tiny", "base", "small", "medium"]
DEFAULT_WHISPER_MODEL = "base"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SUPPORTED_AUDIO_EXTENSIONS = ["mp3", "wav", "m4a", "mp4", "ogg", "webm", "flac"]
