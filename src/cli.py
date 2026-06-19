import os
import sys
import argparse
import logging
import warnings
from pathlib import Path

# Silenciar warnings no críticos de librerías de terceros (ej. torchcodec)
warnings.filterwarnings("ignore", category=UserWarning)


# Agregar la raíz del proyecto al sys.path para que las importaciones de 'src' funcionen siempre
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Intentar auto-relanzar el script usando el Python del entorno virtual 'Speech_to_Text' si 'faster_whisper' no está disponible
try:
    import faster_whisper
except ImportError:
    venv_python = os.path.join(project_root, "Speech_to_Text", "bin", "python")
    if not os.path.exists(venv_python):
        venv_python = os.path.join(project_root, "Speech_to_Text", "bin", "python3")
        
    if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
        print("Aviso: 'faster_whisper' no está instalado en el entorno actual.", file=sys.stderr)
        print("Auto-ejecutando en el entorno virtual 'Speech_to_Text'...", file=sys.stderr)
        os.execve(venv_python, [venv_python] + sys.argv, os.environ)


def setup_cuda_paths():
    """
    Localiza las librerías portables nvidia-cublas instaladas por pip
    y las inyecta en la variable de entorno LD_LIBRARY_PATH para que ctranslate2 las detecte.
    Reinicia el proceso en caliente si es necesario aplicar el cambio.
    """
    try:
        import nvidia.cublas
        
        cublas_path = os.path.join(nvidia.cublas.__path__[0], "lib")
        
        current_ld = os.environ.get("LD_LIBRARY_PATH", "")
        paths_to_add = [cublas_path]
        
        # Filtrar rutas que no estén ya en la variable
        needed = [p for p in paths_to_add if p not in current_ld.split(":")]
        if needed:
            new_ld = ":".join(needed + [current_ld] if current_ld else needed)
            os.environ["LD_LIBRARY_PATH"] = new_ld
            # Re-ejecutar el script actual con el nuevo entorno para que dlopen los cargue
            os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)
    except (ImportError, IndexError, AttributeError):
        # Si no están instaladas por pip o fallan los atributos, continuará usando las del sistema
        pass

# Ejecutar la resolución de CUDA antes de importar cualquier otra cosa
setup_cuda_paths()

# Ahora sí importamos el resto de componentes de la app
from src.procesador import AudioProcessor
from src.generar_acta import MinutesGenerator

def setup_logging():
    """Configura el sistema de logueo básico en consola."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def main():
    setup_logging()
    
    parser = argparse.ArgumentParser(
        description="Transcriptor de audio local privado utilizando aceleración GPU."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input", "-i", type=str, 
        help="Ruta al archivo de audio individual (soporta mp3, wav, m4a, etc.)."
    )
    group.add_argument(
        "--batch", "-b", type=str, 
        help="Ruta a una carpeta con múltiples archivos de audio para transcribir en lote."
    )
    group.add_argument(
        "--acta-only", "-ao", action="store_true",
        help="No realiza transcripción, solo procesa las transcripciones existentes en la salida para generar las actas."
    )
    
    parser.add_argument(
        "--output", "-o", type=str, default="salida", 
        help="Directorio raíz donde se guardarán las transcripciones y actas (por defecto: 'salida')."
    )
    parser.add_argument(
        "--acta", "-a", action="store_true",
        help="Genera automáticamente un acta de reunión estructurada tras finalizar la transcripción."
    )
    parser.add_argument(
        "--llm-model", "-lm", type=str, default="llama3.1:8b",
        help="Modelo local de Ollama a utilizar para generar las actas (por defecto: llama3.1:8b)."
    )
    
    args = parser.parse_args()
    
    output_root = args.output
    
    # Caso 1: Generar actas a partir de transcripciones existentes
    if args.acta_only:
        output_dir = Path(output_root)
        files_to_process = list(output_dir.glob("*_transcripcion.md"))
        if not files_to_process:
            logging.info(f"No se encontraron archivos con sufijo '_transcripcion.md' en '{output_dir}'.")
            sys.exit(0)
            
        logging.info(f"Se procesarán {len(files_to_process)} archivos de transcripción para generar actas.")
        generator = MinutesGenerator(model_name=args.llm_model)
        
        success_count = 0
        for i, file_path in enumerate(files_to_process, 1):
            audio_name = file_path.name.replace("_transcripcion.md", "")
            acta_file = output_dir / f"{audio_name}_acta.md"
            logging.info(f"\n--- [{i}/{len(files_to_process)}] Generando acta para {file_path.name} ---")
            try:
                acta_content = generator.generate_minutes(file_path)
                with open(acta_file, "w", encoding="utf-8") as f:
                    f.write(acta_content)
                logging.info(f"Acta guardada con éxito en: {acta_file}")
                success_count += 1
            except Exception as e:
                logging.error(f"Error procesando '{file_path.name}': {e}")
        logging.info(f"\nActas creadas exitosamente: {success_count}/{len(files_to_process)}")
        sys.exit(0)

    processor = AudioProcessor()
    
    # Caso 2: Procesar un único archivo de audio
    if args.input:
        input_file = args.input
        try:
            processor.process_file(input_file, output_root)
            if args.acta:
                audio_name = Path(input_file).stem
                trans_file = Path(output_root) / f"{audio_name}_transcripcion.md"
                acta_file = Path(output_root) / f"{audio_name}_acta.md"
                logging.info(f"\n--- Generando acta de reunión para {input_file} ---")
                generator = MinutesGenerator(model_name=args.llm_model)
                acta_content = generator.generate_minutes(trans_file)
                with open(acta_file, "w", encoding="utf-8") as f:
                    f.write(acta_content)
                logging.info(f"Acta guardada con éxito en: {acta_file}")
        except Exception as e:
            logging.error(f"Fallo en el procesamiento del archivo: {e}")
            sys.exit(1)
            
    # Caso 3: Procesar en lote
    elif args.batch:
        batch_dir = Path(args.batch)
        if not batch_dir.exists() or not batch_dir.is_dir():
            logging.error(f"El directorio especificado para lote no existe o no es una carpeta: {args.batch}")
            sys.exit(1)
            
        supported_exts = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
        audio_files = [
            f for f in batch_dir.iterdir()
            if f.is_file() and f.suffix.lower() in supported_exts
        ]
        
        if not audio_files:
            logging.warning(f"No se encontraron archivos de audio con extensiones compatibles en '{args.batch}'.")
            sys.exit(0)
            
        logging.info(f"Se encontraron {len(audio_files)} archivos de audio para procesamiento por lote.")
        
        success_count = 0
        generator = MinutesGenerator(model_name=args.llm_model) if args.acta else None
        
        for i, audio_file in enumerate(audio_files, 1):
            audio_name = audio_file.stem
            expected_txt = Path(output_root) / f"{audio_name}_transcripcion.txt"
            
            if expected_txt.exists() and expected_txt.stat().st_size > 0:
                logging.info(f"\n--- [{i}/{len(audio_files)}] Saltando transcripción de {audio_file.name} (ya existe transcripción no vacía en la salida) ---")
                success_transcribed = True
            else:
                logging.info(f"\n--- [{i}/{len(audio_files)}] Transcribiendo {audio_file.name} ---")
                try:
                    processor.process_file(str(audio_file), output_root)
                    success_transcribed = True
                except Exception as e:
                    logging.error(f"Error transcribiendo '{audio_file.name}': {e}. Continuando con el siguiente...")
                    success_transcribed = False
            
            if success_transcribed:
                success_count += 1
                if args.acta:
                    trans_file = Path(output_root) / f"{audio_name}_transcripcion.md"
                    acta_file = Path(output_root) / f"{audio_name}_acta.md"
                    logging.info(f"Generando acta de reunión...")
                    try:
                        acta_content = generator.generate_minutes(trans_file)
                        with open(acta_file, "w", encoding="utf-8") as f:
                            f.write(acta_content)
                        logging.info(f"Acta guardada con éxito en: {acta_file}")
                    except Exception as e:
                        logging.error(f"Error generando acta para '{audio_file.name}': {e}")
                        
        logging.info(f"\n=========================================")
        logging.info(f"Lote finalizado. Procesados exitosamente: {success_count}/{len(audio_files)}")
        logging.info("=========================================")

if __name__ == "__main__":
    main()
