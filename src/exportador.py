import os
import json
from pathlib import Path

class Exporter:
    @staticmethod
    def format_time(seconds: float) -> str:
        """Formatea segundos a un formato legible [HH:MM:SS]."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    @classmethod
    def export(cls, output_dir: str, audio_name: str, segments: list, metadata: dict):
        """
        Exporta la transcripción en Markdown, texto plano y metadatos JSON.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        # Obtener lista de participantes únicos
        unique_speakers = set(seg.get("speaker") for seg in segments if seg.get("speaker"))
        num_speakers = len(unique_speakers)
        
        # 1. Exportar [audio_name]_metadata.json
        meta_file = out_path / f"{audio_name}_metadata.json"
        metadata["num_participantes"] = num_speakers
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)
            
        # 2. Exportar [audio_name]_transcripcion.md (Markdown estructurado)
        md_file = out_path / f"{audio_name}_transcripcion.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(f"# Transcripción: {audio_name}\n\n")
            f.write("## Metadatos del Procesamiento\n")
            f.write(f"- **Fecha:** {metadata.get('fecha_procesamiento')}\n")
            f.write(f"- **Modelo Whisper:** `{metadata.get('modelo')}`\n")
            f.write(f"- **Idioma detectado:** `{metadata.get('idioma')}` (Confianza: {metadata.get('idioma_probabilidad', 0.0):.2%})\n")
            f.write(f"- **Duración del audio:** `{cls.format_time(metadata.get('duracion', 0))}`\n")
            f.write(f"- **Tiempo de procesamiento:** `{cls.format_time(metadata.get('tiempo_procesamiento_seg', 0))}`\n")
            f.write(f"- **Participantes detectados:** `{num_speakers}`\n")
            f.write(f"- **Diarización (Hablantes):** {'Activa (PyAnnote)' if metadata.get('diarizacion_activa') else 'Inactiva'}\n\n")
            f.write("---\n\n")
            
            for seg in segments:
                time_str = cls.format_time(seg["start"])
                # Si se detectó hablante, lo formateamos en negrita
                speaker_str = f"**{seg['speaker']}:** " if seg.get("speaker") else ""
                text = seg["text"].strip()
                f.write(f"[{time_str}] {speaker_str}{text}\n\n")
                
        # 3. Exportar [audio_name]_transcripcion.txt (Texto plano optimizado para LLMs / Ollama)
        txt_file = out_path / f"{audio_name}_transcripcion.txt"
        with open(txt_file, "w", encoding="utf-8") as f:
            f.write(f"Transcripción: {audio_name}\n")
            f.write(f"Fecha de procesamiento: {metadata.get('fecha_procesamiento')}\n")
            f.write(f"Modelo Whisper: {metadata.get('modelo')}\n")
            f.write(f"Idioma detectado: {metadata.get('idioma')} (Confianza: {metadata.get('idioma_probabilidad', 0.0):.2%})\n")
            f.write(f"Duración del audio: {cls.format_time(metadata.get('duracion', 0))}\n")
            f.write(f"Tiempo de procesamiento: {cls.format_time(metadata.get('tiempo_procesamiento_seg', 0))}\n")
            f.write(f"Participantes detectados: {num_speakers}\n")
            f.write("====================\n\n")
            
            for seg in segments:
                time_str = cls.format_time(seg["start"])
                speaker_str = f"[{seg['speaker']}] " if seg.get("speaker") else ""
                text = seg["text"].strip()
                f.write(f"[{time_str}] {speaker_str}{text}\n")
