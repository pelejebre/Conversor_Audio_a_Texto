import os
from pathlib import Path
from dotenv import load_dotenv

# Cargar variables del archivo .env
load_dotenv()

class Config:
    # Configuración de Whisper
    MODEL = os.getenv("MODEL", "large-v3")
    DEVICE = os.getenv("DEVICE", "cuda")
    COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16")
    LANGUAGE = os.getenv("LANGUAGE", "es")
    VAD_FILTER = os.getenv("VAD_FILTER", "true").lower() in ("true", "1", "yes")
    BEAM_SIZE = int(os.getenv("BEAM_SIZE", "5"))
    CONDITION_ON_PREVIOUS_TEXT = os.getenv("CONDITION_ON_PREVIOUS_TEXT", "false").lower() in ("true", "1", "yes")
    
    # Directorio de descarga para los modelos de Whisper
    MODELS_DIR = os.getenv("MODELS_DIR", str(Path.home() / ".ollama" / "models" / "whisper"))
    
    # Configuración de Diarización (Identificación de Hablantes)
    DIARIZATION = os.getenv("DIARIZATION", "false").lower() in ("true", "1", "yes")
    HF_TOKEN = os.getenv("HF_TOKEN", "")

    @classmethod
    def get_whisper_kwargs(cls):
        """Devuelve los argumentos de configuración para instanciar WhisperModel."""
        return {
            "model_size_or_path": cls.MODEL,
            "device": cls.DEVICE,
            "compute_type": cls.COMPUTE_TYPE,
            "download_root": cls.MODELS_DIR
        }
