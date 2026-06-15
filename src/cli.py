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
    Localiza las librerías portables nvidia-cublas y nvidia-cudnn instaladas por pip
    y las inyecta en la variable de entorno LD_LIBRARY_PATH para que ctranslate2 las detecte.
    Reinicia el proceso en caliente si es necesario aplicar el cambio.
    """
    try:
        import nvidia.cublas
        import nvidia.cudnn
        
        cublas_path = os.path.join(nvidia.cublas.__path__[0], "lib")
        cudnn_path = os.path.join(nvidia.cudnn.__path__[0], "lib")
        
        current_ld = os.environ.get("LD_LIBRARY_PATH", "")
        paths_to_add = [cublas_path, cudnn_path]
        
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
# setup_cuda_paths()

# Ahora sí importamos el resto de componentes de la app
from src.procesador import AudioProcessor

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
    parser.add_argument(
        "--output", "-o", type=str, default="salida", 
        help="Directorio raíz donde se guardarán las transcripciones (por defecto: 'salida')."
    )
    
    args = parser.parse_args()
    
    processor = AudioProcessor()
    output_root = args.output
    
    if args.input:
        input_file = args.input
        try:
            processor.process_file(input_file, output_root)
        except Exception as e:
            logging.error(f"Fallo en el procesamiento del archivo: {e}")
            sys.exit(1)
            
    elif args.batch:
        batch_dir = Path(args.batch)
        if not batch_dir.exists() or not batch_dir.is_dir():
            logging.error(f"El directorio especificado para lote no existe o no es una carpeta: {args.batch}")
            sys.exit(1)
            
        # Formatos de audio soportados comunes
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
        for i, audio_file in enumerate(audio_files, 1):
            audio_name = audio_file.stem
            expected_txt = Path(output_root) / f"{audio_name}_transcripcion.txt"
            
            if expected_txt.exists() and expected_txt.stat().st_size > 0:
                logging.info(f"\n--- [{i}/{len(audio_files)}] Saltando {audio_file.name} (ya existe transcripción no vacía en la salida) ---")
                success_count += 1
                continue
                
            logging.info(f"\n--- [{i}/{len(audio_files)}] Procesando {audio_file.name} ---")
            try:
                processor.process_file(str(audio_file), output_root)
                success_count += 1
            except Exception as e:
                logging.error(f"Error procesando '{audio_file.name}': {e}. Continuando con el siguiente...")
                
        logging.info(f"\n=========================================")
        logging.info(f"Lote finalizado. Procesados exitosamente: {success_count}/{len(audio_files)}")
        logging.info("=========================================")

if __name__ == "__main__":
    main()
