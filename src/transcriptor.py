import logging
from faster_whisper import WhisperModel
from src.config import Config

logger = logging.getLogger(__name__)

class AudioTranscriber:
    def __init__(self):
        kwargs = Config.get_whisper_kwargs()
        logger.info(f"Cargando modelo Whisper '{kwargs['model_size_or_path']}' en '{kwargs['device']}' ({kwargs['compute_type']})...")
        logger.info(f"Directorio de modelos: {kwargs['download_root']}")
        
        try:
            # Inicializar el modelo Whisper optimizado
            self.model = WhisperModel(**kwargs)
            logger.info("Modelo Whisper cargado exitosamente en GPU.")
        except Exception as e:
            logger.error(f"Error al cargar el modelo Whisper en GPU: {e}")
            logger.info("Intentando cargar en CPU como plan de respaldo...")
            try:
                kwargs["device"] = "cpu"
                kwargs["compute_type"] = "int8"
                self.model = WhisperModel(**kwargs)
                logger.info("Modelo Whisper cargado exitosamente en CPU.")
            except Exception as cpu_error:
                logger.error(f"Error crítico: No se pudo cargar el modelo tampoco en CPU: {cpu_error}")
                raise cpu_error

    def transcribe(self, input_file: str):
        """
        Transcribe el archivo de audio.
        Devuelve:
            segments: Un generador de segmentos de transcripción.
            info: Objeto con información del audio (duración, idioma detectado, etc).
        """
        logger.info(f"Iniciando decodificación y transcripción de: {input_file}")
        
        segments, info = self.model.transcribe(
            input_file,
            beam_size=Config.BEAM_SIZE,
            language=Config.LANGUAGE if Config.LANGUAGE != "auto" else None,
            vad_filter=Config.VAD_FILTER,
            condition_on_previous_text=Config.CONDITION_ON_PREVIOUS_TEXT
        )
        
        return segments, info
