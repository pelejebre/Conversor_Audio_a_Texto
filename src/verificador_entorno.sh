#!/usr/bin/env bash

# Script para verificar, crear e instalar dependencias del entorno de Transcripción Local (Speech_to_Text)
# Diseñado para ejecutarse bajo Python 3.13 con soporte de GPU (NVIDIA RTX 4090)

set -u
set -o pipefail

ENV_NAME="Speech_to_Text"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PATH="${ROOT_DIR}/${ENV_NAME}"
REQ_FILE="${ROOT_DIR}/requerimientos.txt"

CRITICAL_FAIL=0
WARN_COUNT=0

# Colores para salida en consola
ok() {
    printf '\e[32m[OK]\e[0m %s\n' "$1"
}

info() {
    printf '\e[34m[INFO]\e[0m %s\n' "$1"
}

warn() {
    printf '\e[33m[WARN]\e[0m %s\n' "$1"
    WARN_COUNT=$((WARN_COUNT + 1))
}

fail() {
    printf '\e[31m[FAIL]\e[0m %s\n' "$1"
    CRITICAL_FAIL=1
}

section() {
    printf '\n\e[1m=== %s ===\e[0m\n' "$1"
}

section "Verificador de Entorno Local (Speech-to-Text)"
printf 'Directorio Raíz  : %s\n' "${ROOT_DIR}"
printf 'Entorno Virtual  : %s\n' "${ENV_NAME}"
printf 'Archivo Reqs     : %s\n' "${REQ_FILE}"

# 1) Comprobar y Crear el Entorno Virtual
section "1) Validación y Activación del Entorno Virtual"
if [[ ! -d "${VENV_PATH}" || ! -f "${VENV_PATH}/bin/activate" ]]; then
    info "El entorno virtual '${ENV_NAME}' no existe en la raíz. Creándolo..."
    if python3 -m venv "${VENV_PATH}"; then
        ok "Entorno virtual '${ENV_NAME}' creado correctamente."
    else
        fail "No se pudo crear el entorno virtual. Asegúrate de tener 'python3-venv' instalado."
        exit 1
    fi
else
    ok "Entorno virtual '${ENV_NAME}' detectado."
fi

# Activar el entorno virtual
source "${VENV_PATH}/bin/activate"
ok "Entorno virtual activado."

# 2) Configurar variables de entorno CUDA (LD_LIBRARY_PATH) dinámicamente en la sesión
section "2) Resolución Dinámica de Rutas CUDA (Pip)"
# Localizar site-packages del entorno virtual activo
SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])" 2>/dev/null || true)
if [[ -n "${SITE_PACKAGES}" ]]; then
    CUBLAS_DIR="${SITE_PACKAGES}/nvidia/cublas/lib"
    CUDNN_DIR="${SITE_PACKAGES}/nvidia/cudnn/lib"
    
    if [[ -d "${CUBLAS_DIR}" && -d "${CUDNN_DIR}" ]]; then
        # Inyectar rutas CUDA locales para la ejecución de este script
        export LD_LIBRARY_PATH="${CUBLAS_DIR}:${CUDNN_DIR}:${LD_LIBRARY_PATH:-}"
        ok "Librerías CUDA locales inyectadas en LD_LIBRARY_PATH."
    else
        warn "Librerías CUDA portables no encontradas en site-packages. Se instalarán con requerimientos.txt."
    fi
else
    warn "No se pudo determinar el directorio site-packages del entorno virtual."
fi

# 3) Comprobación de dependencias de requerimientos.txt
section "3) Validación de Dependencias de Python"

run_requirements_check() {
    # Ejecuta el script de python inline para validar si los paquetes instalados cumplen con requerimientos.txt
    python3 - "${REQ_FILE}" <<'PY'
import sys
import re
from importlib import metadata as md

req_file = sys.argv[1]
failed = False

try:
    from packaging.requirements import Requirement
except ImportError:
    Requirement = None

try:
    with open(req_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
except Exception as e:
    print(f"[FAIL] No se pudo leer el archivo de dependencias: {e}")
    sys.exit(1)

requirements = []
for line in lines:
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    line = line.split("#", 1)[0].strip()
    if not line:
        continue
    requirements.append(line)

missing = []
conflict = []

for req_line in requirements:
    if Requirement is not None:
        try:
            req_obj = Requirement(req_line)
            pkg_name = req_obj.name
            spec = req_obj.specifier
        except Exception:
            pkg_name = re.split(r"[<>=!~]", req_line, maxsplit=1)[0].strip()
            spec = None
    else:
        pkg_name = re.split(r"[<>=!~]", req_line, maxsplit=1)[0].strip()
        spec = None

    try:
        try:
            inst_ver = md.version(pkg_name)
        except md.PackageNotFoundError:
            # Intentar con guión bajo
            inst_ver = md.version(pkg_name.replace("-", "_"))
    except md.PackageNotFoundError:
        missing.append(req_line)
        continue

    if spec is not None and str(spec):
        if inst_ver not in spec:
            conflict.append(f"{pkg_name} (instalado: {inst_ver}) no cumple {spec}")

if missing:
    print(f"[FAIL] Paquetes faltantes: {', '.join(missing)}")
    sys.exit(1)
if conflict:
    print(f"[FAIL] Conflictos de versión: {', '.join(conflict)}")
    sys.exit(1)

print("[OK] Todos los paquetes requeridos están conformes.")
sys.exit(0)
PY
}

if [[ ! -f "${REQ_FILE}" ]]; then
    fail "No existe el archivo de dependencias requerimientos.txt en la raíz."
else
    # Ejecutar la verificación inicial
    if run_requirements_check; then
        ok "Todas las dependencias de requerimientos.txt están instaladas y en su versión correcta."
    else
        info "Se detectaron dependencias faltantes o desactualizadas. Procediendo a instalar/actualizar dependencias..."
        pip install --upgrade pip setuptools wheel
        if pip install -r "${REQ_FILE}"; then
            ok "Instalación de dependencias completada."
            
            # Recargar rutas de CUDA en caso de que se hayan instalado recién
            SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])" 2>/dev/null || true)
            if [[ -n "${SITE_PACKAGES}" ]]; then
                CUBLAS_DIR="${SITE_PACKAGES}/nvidia/cublas/lib"
                CUDNN_DIR="${SITE_PACKAGES}/nvidia/cudnn/lib"
                if [[ -d "${CUBLAS_DIR}" && -d "${CUDNN_DIR}" ]]; then
                    export LD_LIBRARY_PATH="${CUBLAS_DIR}:${CUDNN_DIR}:${LD_LIBRARY_PATH:-}"
                fi
            fi
            
            # Volver a verificar
            if run_requirements_check; then
                ok "Verificación de dependencias exitosa tras la instalación."
            else
                fail "La verificación falló incluso después de ejecutar pip install."
            fi
        else
            fail "Error al instalar las dependencias con pip."
        fi
    fi
fi

# 4) Comprobar aceleración GPU de CUDA en ctranslate2
section "4) Verificación de Aceleración por GPU (NVIDIA)"
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO=$(nvidia-smi -L 2>/dev/null || true)
    if [[ -n "${GPU_INFO}" ]]; then
        if echo "${GPU_INFO}" | grep -qi '4090'; then
            ok "nvidia-smi detecta una GPU NVIDIA RTX 4090. Excelente hardware para transcripción local."
        else
            ok "nvidia-smi detecta GPU(s): ${GPU_INFO}"
        fi
        
        # Test de carga CUDA en ctranslate2
        GPU_TEST=$(python3 - <<'PY'
import sys
try:
    import ctranslate2
    ctypes = ctranslate2.get_supported_compute_types("cuda")
    if "float16" in ctypes or "int8_float16" in ctypes:
        print("PASS")
    else:
        print(f"FAIL: compute types supported on cuda: {ctypes}")
except Exception as e:
    print(f"ERROR: {e}")
PY
)
        if [[ "${GPU_TEST}" == "PASS" ]]; then
            ok "El motor ctranslate2 cargó correctamente y tiene soporte CUDA (float16 activo)."
        else
            fail "ctranslate2 no pudo validar el soporte CUDA. Detalles: ${GPU_TEST}"
        fi
    else
        warn "nvidia-smi está disponible pero no se pudo leer la información de la GPU."
    fi
else
    fail "No se encontró nvidia-smi en el sistema. Asegúrate de tener instalados los drivers oficiales de NVIDIA."
fi

# 5) Comprobar Diarización (pyannote.audio) si está activa en el .env
section "5) Comprobación de Diarización de Hablantes (Opcional)"
DIARIZATION_ENABLED=$(grep -i '^DIARIZATION=true' "${ROOT_DIR}/.env" || true)

if [[ -n "${DIARIZATION_ENABLED}" ]]; then
    info "Diarización (Speaker Diarization) está habilitada en tu archivo .env. Verificando dependencias..."
    DIAR_TEST=$(python3 - <<'PY'
import sys
try:
    import torch
    import pyannote.audio
    if torch.cuda.is_available():
        print("PASS")
    else:
        print("NO_CUDA")
except ImportError as e:
    print(f"IMPORT_ERR:{e.name if hasattr(e, 'name') else str(e)}")
PY
)
    if [[ "${DIAR_TEST}" == "PASS" ]]; then
        ok "PyTorch y pyannote.audio están instalados correctamente con soporte CUDA para GPU."
    elif [[ "${DIAR_TEST}" == "NO_CUDA" ]]; then
        warn "PyTorch está instalado pero no detecta CUDA (GPU). La diarización se ejecutará en CPU (más lento)."
    else
        info "Instalando paquetes opcionales para la identificación de hablantes (PyTorch + PyAnnote)..."
        if pip install torch torchvision torchaudio pyannote.audio; then
            ok "Instalación de dependencias de diarización completada."
            # Volver a comprobar
            DIAR_TEST_RETRIES=$(python3 - -c "import torch, pyannote.audio; print('PASS' if torch.cuda.is_available() else 'NO_CUDA')" 2>/dev/null || echo "FAIL")
            if [[ "${DIAR_TEST_RETRIES}" == "PASS" ]]; then
                ok "Diarización verificada con éxito tras la instalación (con aceleración GPU)."
            else
                warn "Se instaló la diarización pero PyTorch no detecta CUDA. Correrá en CPU."
            fi
        else
            warn "No se pudieron instalar los paquetes de diarización. El transcriptor básico seguirá funcionando normalmente."
        fi
    fi
else
    ok "Diarización inactiva en .env (se omiten chequeos de PyTorch/PyAnnote)."
fi

# 6) Comprobación de FFmpeg
section "6) Verificación de FFmpeg (Decodificador)"
if command -v ffmpeg >/dev/null 2>&1; then
    ok "FFmpeg detectado en el sistema."
else
    warn "FFmpeg no está en el PATH de tu sistema. Whisper utilizará PyAV de manera interna para decodificar,"
    printf '       pero es muy recomendable que lo instales en el sistema operativo mediante: sudo apt install ffmpeg\n'
fi

# Resumen Final
section "Resumen Final del Entorno"
if [[ ${CRITICAL_FAIL} -eq 0 ]]; then
    printf '\e[32m[OK] Entorno "%s" listo para transcribir en GPU RTX 4090.\e[0m\n' "${ENV_NAME}"
    if [[ ${WARN_COUNT} -gt 0 ]]; then
        printf '[WARN] Se registraron %d advertencia(s) menores (no críticas).\n' "${WARN_COUNT}"
    fi
    exit 0
else
    printf '\e[31m[FAIL] El entorno no está listo. Corrige los fallos mostrados arriba.\e[0m\n'
    exit 1
fi