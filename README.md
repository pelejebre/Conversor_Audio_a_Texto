# Transcriptor local de audios a texto (Speech-to-Text)

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![faster-whisper](https://img.shields.io/badge/faster--whisper-1.2.1-FF6F00?style=flat-square)](https://github.com/SYSTRAN/faster-whisper)
[![CUDA](https://img.shields.io/badge/CUDA-RTX%204090-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://nvidia.com)
[![PyAnnote](https://img.shields.io/badge/PyAnnote-4.0.4-8B5CFE?style=flat-square)](https://github.com/pyannote/pyannote-audio)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-yellow?style=flat-square)](LICENSE)

Este es un transcriptor de audio a texto privado, diseñado para ejecutarse completamente de forma local utilizando aceleración por hardware (NVIDIA GPU con CUDA) y optimizado con `faster-whisper`.

## Características
- **100% local y privado**: No requiere conexión a internet para transcribir.
- **Optimizado para GPU**: Ejecución rápida en una tarjeta NVIDIA RTX.
- **Evita OOM (Out Of Memory)**: Utiliza `faster-whisper` (CTranslate2) con quantización float16, lo que mantiene un uso de VRAM constante de aprox. 4.5 GB para audios de cualquier duración (1 a 3+ horas).
- **Formatos duales**: Genera un archivo `.md` (Markdown con formato) y un archivo `.txt` (texto plano ideal para copiar a LLMs locales).
- **Auto-resolución de CUDA**: El script localiza automáticamente las librerías cuBLAS y cuDNN instaladas en el entorno virtual de Python para que no tengas problemas de rutas.
- **Identificación de hablantes (opcional)**: Soporte integrado para etiquetar participantes (`[Participante 1]`, `[Participante 2]`) mediante la integración de **PyAnnote Audio**.

---

## Estructura del proyecto

```text
Conversor_Audio_a_Texto/
├── src/
│   ├── cli.py         # Interfaz de comandos y resolución de CUDA
│   ├── config.py      # Carga de variables del archivo .env
│   ├── transcriptor.py # Carga e inferencia de Whisper
│   ├── procesador.py   # Orquestador del flujo
│   └── exportador.py    # Generador de archivos de salida (.md, .txt)
├── entrada/           # Carpeta para colocar los archivos de audio
├── salida/            # Carpeta autogenerada con los resultados
├── .env               # Configuración local de variables de entorno
├── requerimientos.txt # Dependencias de Python
└── README.md          
```

---

## Requisitos previos

### 1. Instalar FFmpeg en el sistema
Whisper requiere la herramienta del sistema `ffmpeg` para decodificar los audios. En Ubuntu/Debian se instala con:
```bash
sudo apt update && sudo apt install -y ffmpeg
```

---

## Instalación y configuración

El proyecto incluye un script de automatización (`src/verificador_entorno.sh`) que verifica la presencia del entorno virtual `Speech_to_Text`, lo crea si no existe, actualiza `pip`, instala y valida todas las dependencias de `requerimientos.txt` y comprueba la aceleración GPU.

### 1. Inicializar el entorno
Simplemente ejecuta desde el directorio raíz del proyecto:
```bash
./src/verificador_entorno.sh
```

### 2. Activar el entorno virtual
Una vez completado con éxito el paso anterior, activa el entorno virtual para ejecutar la aplicación:
```bash
source Speech_to_Text/bin/activate
```

---

## Configuración (.env)
Edita el archivo `.env` para ajustar los parámetros:
- `MODEL`: El modelo de Whisper a usar (por defecto `large-v3` para máxima precisión).
- `DEVICE`: Cambiar a `cuda` para GPU (recomendado) o `cpu`.
- `COMPUTE_TYPE`: `float16` para GPU, `int8` para CPU.
- `LANGUAGE`: Código de idioma (ej: `es` para español, o `auto` para detección automática).
- `MODELS_DIR`: Carpeta donde se guardará el modelo de Whisper para centralizarlo con tus otros modelos locales.

---

## Instrucciones de uso

Activa siempre tu entorno virtual antes de ejecutar el programa:
```bash
source Speech_to_Text/bin/activate
```

### Transcribir un archivo individual
Coloca el audio (ej: `[nombre_audio].mp3`) en la carpeta `entrada/` y ejecuta:
```bash
python3 src/cli.py --input entrada/[nombre_audio].mp3
```

> [!TIP]
> **Nombres de archivo con espacios o paréntesis:**
> Si el archivo de audio contiene espacios, paréntesis u otros caracteres especiales, asegúrate de envolver la ruta entre comillas dobles:
> ```bash
> python3 src/cli.py --input "entrada/[nombre_audio].mp3"
> ```

### Transcribir una carpeta completa (Procesamiento por Lotes)
Coloca múltiples archivos en la carpeta `entrada/` y ejecútalos todos seguidos:
```bash
python3 src/cli.py --batch entrada/
```

### Cambiar carpeta de salida
Por defecto, las transcripciones se guardan en la carpeta `salida/`. Puedes cambiar la carpeta raíz usando el parámetro `-o` o `--output`:
```bash
python3 src/cli.py --input entrada/[nombre_audio].mp3 --output mis_transcripciones/
```

### Generación de actas de reunión (Ollama LLM)
El sistema incluye la capacidad de procesar las transcripciones de voz para generar actas de reunión estructuradas, coherentes y sintéticas, filtrando charlas informales y organizando las conclusiones por bloques temáticos con compromisos claros.

Esta funcionalidad requiere que **Ollama** se esté ejecutando de forma local y disponga de un modelo compatible cargado (por defecto `llama3.1:8b`).

1. **Generar acta automáticamente tras transcribir**:
   ```bash
   python3 src/cli.py --input entrada/[nombre_audio].mp3 --acta
   ```
   También funciona en modo batch para procesar una carpeta completa:
   ```bash
   python3 src/cli.py --batch entrada/ --acta
   ```

2. **Generar actas de transcripciones ya existentes**:
   Si ya tienes archivos `*_transcripcion.md` generados en la carpeta `salida/` y solo quieres crear las actas correspondientes:
   ```bash
   python3 src/cli.py --acta-only
   ```

3. **Utilizar un modelo de LLM diferente**:
   Puedes pasar un modelo específico de tu catálogo de Ollama mediante `--llm-model`:
   ```bash
   python3 src/cli.py --acta-only --llm-model qwen3.5:128k
   ```

---

## Resultados generados

Todas las transcripciones se guardan directamente en el directorio `salida/` con el nombre del archivo de audio como prefijo:

1. **`[nombre_audio]_transcripcion.md`**: Transcripción estructurada en Markdown con marcas de tiempo en formato `[HH:MM:SS]` y etiquetas de participantes si está activo.
2. **`[nombre_audio]_transcripcion.txt`**: Archivo de texto plano directo con una cabecera de metadatos completa (duración, fecha, participantes) y marcas de tiempo, ideal para copiar a LLMs locales / Ollama.
3. **`[nombre_audio]_log.txt`**: Logs detallados del proceso de ejecución de ese audio específico.

---

## Ejemplo de salida (TXT)

A continuación se muestra un ejemplo del formato de texto plano (`.txt`) generado para un archivo de audio:

```text
Transcripción: mi_archivo_de_audio
Fecha de procesamiento: 2026-06-15 21:29:27
Modelo Whisper: large-v3
Idioma detectado: es (Confianza: 100.00%)
Duración del audio: 00:01:03
Tiempo de procesamiento: 00:00:07
Participantes detectados: 2
====================

[00:00:00] [Participante 01] Bienvenidos a esta sesión sobre IA local y rendimiento en GPU.
[00:00:05] [Participante 02] Hola a todos, gracias por invitarme, me parece un tema apasionante.
```

---

## Rendimiento y consumo de VRAM (RTX 4090)

En un entorno con una tarjeta gráfica NVIDIA RTX 4090, se registran las siguientes métricas de rendimiento de VRAM:
- **VRAM Inicial (Sistema en reposo)**: `~586 MB`
- **VRAM Pico durante ejecución**: `~7086 MB`
- **VRAM Neta consumida por la aplicación**: `~6500 MB (~6.35 GB)`
  *(~4.5 GB del modelo Whisper large-v3 y ~1.8 GB del pipeline de Diarización de PyAnnote)*

---

## Licencias y modelos utilizados

Este software se ejecuta de forma 100% privada y local bajo las siguientes licencias de código abierto:

1. **Whisper (`Systran/faster-whisper-large-v3`)**:
   - **Licencia**: MIT License.
   - **Descripción**: Implementación optimizada de la arquitectura de Whisper de OpenAI utilizando CTranslate2.
2. **PyAnnote Audio (`pyannote/speaker-diarization-3.1`)**:
   - **Licencia**: MIT License.
   - **Descripción**: Redes neuronales especializadas en diarización e identificación de hablantes en audios.
3. **PyTorch**:
   - **Licencia**: BSD-style License.
   - **Descripción**: Framework subyacente para operaciones con tensores y aceleración GPU (CUDA).
4. **FFmpeg**:
   - **Licencia**: LGPL / GPL License.
   - **Descripción**: Herramienta del sistema para la decodificación y remuestreo de archivos multimedia.

---

## Activación de la identificación de hablantes (Diarización)

La identificación de hablantes no viene activa por defecto debido a que requiere dependencias adicionales y acuerdos de Hugging Face. Si deseas activarla:

1. **Instala PyTorch y PyAnnote**:
   Con tu entorno virtual activo, instala las librerías necesarias:
   ```bash
   pip install torch torchvision torchaudio pyannote.audio
   ```
2. **Acepta los términos del modelo**:
   Crea una cuenta en Hugging Face y acepta las condiciones de uso de estos dos modelos:
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
3. **Obtén tu token**:
   Ve a la sección de configuración de Hugging Face en [Access Tokens](https://huggingface.co/settings/tokens) y crea un token tipo *Read*.
4. **Actualiza tu `.env`**:
   Configura las siguientes variables en tu archivo `.env`:
   ```ini
   DIARIZATION=true
   HF_TOKEN=tu_token_de_hugging_face_aqui
   ```
Una vez configurado, ejecuta el transcriptor normalmente. La primera ejecución descargará los modelos de PyAnnote (unos 1.5GB) y a partir de ahí funcionará de manera offline y local.

---

## Solución de problemas frecuentes (Troubleshooting)

- **Error `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH` u otros errores de CUDA:**
  Este error ocurre si hay un desajuste entre los drivers del sistema y las versiones de PyTorch. Ejecuta `./src/verificador_entorno.sh` para forzar la instalación de las librerías cuDNN correctas y enlazar automáticamente `LD_LIBRARY_PATH`.

- **Error `operator torchvision::nms does not exist`:**
  Ocurre si se actualizó PyTorch sin alinear `torchvision`. De nuevo, ejecutar `./src/verificador_entorno.sh` restaurará el entorno a un estado estable con las versiones congeladas en `requerimientos.txt`.

- **Error de conexión o 403 Forbidden en PyAnnote:**
  Comprueba que has aceptado las condiciones de uso en la web de Hugging Face para los modelos de diarización y segmentación, y que tu `HF_TOKEN` es un token de lectura válido y está correctamente guardado en tu archivo `.env`.
