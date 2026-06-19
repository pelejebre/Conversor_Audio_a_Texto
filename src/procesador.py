import os
import time
import logging
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from src.config import Config
from src.transcriptor import AudioTranscriber
from src.exportador import Exporter

logger = logging.getLogger(__name__)

class AudioProcessor:
    def __init__(self):
        # El inicializador del transcritor se ejecutará cuando se inicie la transcripción
        self.transcriber = None

    def _setup_file_logger(self, output_dir: str, audio_name: str):
        """Añade un manejador de archivo para guardar el log en la carpeta de salida en tiempo real."""
        log_path = Path(output_dir) / f"{audio_name}_log.txt"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        file_handler.setLevel(logging.INFO)
        
        logging.getLogger().addHandler(file_handler)
        return file_handler

    def _remove_file_logger(self, file_handler):
        """Cierra y remueve el manejador del log del archivo."""
        if file_handler:
            file_handler.close()
            logging.getLogger().removeHandler(file_handler)

    def _run_diarization(self, input_file: str) -> list:
        """Ejecuta la identificación de hablantes utilizando PyAnnote."""
        try:
            import torch
            from pyannote.audio import Pipeline
            
            # Aplicar patch para evitar el bug de start >= duration en pyannote.audio/torchcodec
            try:
                from pyannote.audio.core.io import Audio
                if not hasattr(Audio, "_original_crop"):
                    Audio._original_crop = Audio.crop
                    def patched_crop(self, file, segment, mode="raise"):
                        try:
                            duration = self.get_duration(file)
                        except Exception:
                            duration = None
                        if duration is not None and segment.start >= duration:
                            if mode == "raise":
                                raise ValueError(
                                    f"requested chunk with start time (t={segment.start:.3f}s) "
                                    f"greater than or equal to file duration ({duration:.3f}s)."
                                )
                            from pyannote.core import Segment as LibSegment
                            # Usar un segmento inicial pequeño y válido para determinar canales, dtype, device y sample_rate
                            valid_segment = LibSegment(0.0, min(0.01, duration))
                            waveform, sample_rate = self._original_crop(file, valid_segment, mode=mode)
                            expected_samples = self.get_num_samples(segment.duration, sample_rate)
                            import torch
                            # Asegurarse de que el número de canales sea al menos 1 para evitar tensores vacíos
                            num_channels = waveform.shape[0] if waveform.shape[0] > 0 else 1
                            padded_waveform = torch.zeros(
                                (num_channels, expected_samples),
                                dtype=waveform.dtype,
                                device=waveform.device
                            )
                            return padded_waveform, sample_rate
                        return self._original_crop(file, segment, mode=mode)
                    Audio.crop = patched_crop
            except Exception as patch_err:
                logger.warning(f"No se pudo aplicar el parche a pyannote.audio.Audio.crop: {patch_err}")
        except ImportError:
            raise ImportError(
                "Las dependencias para diarización no están instaladas.\n"
                "Para activarla, instala PyTorch y PyAnnote ejecutando:\n"
                "pip install torch torchvision torchaudio pyannote.audio"
            )

        if not Config.HF_TOKEN:
            raise ValueError(
                "DIARIZATION está activo pero HF_TOKEN no está definido en el archivo .env.\n"
                "Acepta los términos de pyannote/speaker-diarization-3.1 en HuggingFace y provee un token."
            )

        logger.info("Inicializando pipeline de Diarización de PyAnnote...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        try:
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=Config.HF_TOKEN
            )
            if pipeline is None:
                raise ValueError("No se pudo descargar el modelo de PyAnnote. Verifica tu token (HF_TOKEN) y accesos.")
            pipeline.to(device)
        except Exception as e:
            logger.error(f"Error al descargar o inicializar el pipeline de PyAnnote: {e}")
            raise e

        logger.info(f"Ejecutando diarización en {device}. Esto puede tardar unos minutos...")
        start_time = time.time()
        
        try:
            diarization_res = pipeline(input_file)
        except Exception as run_err:
            if device.type == "cuda":
                logger.warning(f"Fallo en diarización por GPU ({run_err}). Re-intentando en CPU...")
                device = torch.device("cpu")
                pipeline.to(device)
                diarization_res = pipeline(input_file)
            else:
                raise run_err
        # Extraer Annotation si devuelve un DiarizeOutput (pyannote.audio v3.1+)
        if hasattr(diarization_res, "speaker_diarization"):
            annotation = diarization_res.speaker_diarization
        else:
            annotation = diarization_res
        
        turns = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            # Parsear el identificador SPEAKER_00 a Participante 01
            try:
                num = int(speaker.split("_")[-1]) + 1
                spk_name = f"Participante {num:02d}"
            except (ValueError, IndexError):
                spk_name = speaker
            turns.append((turn.start, turn.end, spk_name))
            
        elapsed = time.time() - start_time
        logger.info(f"Diarización completada en {elapsed:.2f}s. Se detectaron {len(set(t[2] for t in turns))} participantes.")
        return turns

    def _assign_speakers(self, segments: list, speaker_turns: list) -> list:
        """Asocia cada segmento de texto de Whisper al participante correcto basado en la superposición temporal."""
        if not speaker_turns:
            for seg in segments:
                seg["speaker"] = ""
            return segments

        logger.info("Alineando segmentos de texto con turnos de los hablantes...")
        aligned_segments = []
        
        for seg in segments:
            seg_start = seg["start"]
            seg_end = seg["end"]
            
            # Medir superposición de tiempo con cada turno
            overlaps = {}
            for t_start, t_end, speaker in speaker_turns:
                overlap_start = max(seg_start, t_start)
                overlap_end = min(seg_end, t_end)
                overlap_len = max(0.0, overlap_end - overlap_start)
                
                if overlap_len > 0:
                    overlaps[speaker] = overlaps.get(speaker, 0.0) + overlap_len
            
            if overlaps:
                # El hablante que más tiempo haya hablado durante este segmento es asignado
                best_speaker = max(overlaps, key=overlaps.get)
            else:
                best_speaker = "Participante Desconocido"
                
            aligned_segments.append({
                "start": seg_start,
                "end": seg_end,
                "text": seg["text"],
                "speaker": best_speaker
            })
            
        return aligned_segments

    def process_file(self, input_file: str, output_root: str):
        """Procesa un archivo de audio de principio a fin."""
        start_time = time.time()
        input_path = Path(input_file)
        
        if not input_path.exists():
            raise FileNotFoundError(f"El archivo de entrada no existe: {input_file}")
            
        audio_name = input_path.stem
        output_dir = Path(output_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configurar log en archivo
        file_handler = self._setup_file_logger(output_dir, audio_name)
        
        logger.info("=========================================")
        logger.info(f"Procesando: {input_path.name}")
        logger.info(f"Carpeta de salida: {output_dir}")
        logger.info("=========================================")

        speaker_turns = []
        diarization_activa = False

        try:
            # 1. Ejecutar diarización si está habilitada
            if Config.DIARIZATION:
                try:
                    speaker_turns = self._run_diarization(str(input_path))
                    diarization_activa = True
                except Exception as e:
                    logger.error(f"Error durante la diarización de hablantes: {e}")
                    logger.warning("El proceso continuará solo con la transcripción (sin diarizar).")
            
            # 2. Inicializar el motor de transcripción (Whisper)
            if not self.transcriber:
                self.transcriber = AudioTranscriber()
                
            # 3. Transcribir
            segments_gen, info = self.transcriber.transcribe(str(input_path))
            total_duration = info.duration
            idioma_detectado = info.language
            idioma_prob = info.language_probability
            
            logger.info(f"Idioma detectado: {idioma_detectado} ({idioma_prob:.2%})")
            logger.info(f"Duración total: {total_duration:.2f}s")
            logger.info("Transcribiendo contenido...")

            # 4. Consumir el generador mostrando una barra de progreso en CLI
            raw_segments = []
            with tqdm(total=total_duration, unit="s", desc=f"Progreso [{audio_name}]") as pbar:
                last_end = 0.0
                for segment in segments_gen:
                    raw_segments.append({
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text
                    })
                    # Actualizar barra de progreso con el avance temporal del audio
                    pbar.update(segment.end - last_end)
                    last_end = segment.end
            
            # Asegurar que el progreso termina en el 100% de la duración si Whisper avanzó
            if last_end < total_duration:
                pbar.update(total_duration - last_end)
                
            # 5. Alinear transcripción con los hablantes
            final_segments = self._assign_speakers(raw_segments, speaker_turns)
            
            # 6. Generar metadatos finales
            elapsed_time = time.time() - start_time
            metadata = {
                "idioma": idioma_detectado,
                "idioma_probabilidad": idioma_prob,
                "duracion": total_duration,
                "modelo": Config.MODEL,
                "tiempo_procesamiento_seg": elapsed_time,
                "diarizacion_activa": diarization_activa,
                "fecha_procesamiento": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            # 7. Exportar resultados
            logger.info("Guardando archivos de transcripción...")
            Exporter.export(
                output_dir=str(output_dir),
                audio_name=audio_name,
                segments=final_segments,
                metadata=metadata
            )
            
            logger.info(f"Procesamiento completado con éxito en {elapsed_time:.2f}s.")
            
        except Exception as e:
            logger.error(f"Error crítico procesando el archivo: {e}", exc_info=True)
            raise e
        finally:
            self._remove_file_logger(file_handler)
