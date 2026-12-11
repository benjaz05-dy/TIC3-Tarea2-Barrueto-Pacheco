#!/usr/bin/env bash
# =====================================================================
#  Entrena los modelos REDUCIDOS para el ESP32-S3 y los exporta a C
#  Uso:   ./entrenar.sh                          (dataset de ejemplo)
#         ./entrenar.sh ../../datos/mis_datos.csv
#  Resultado: ../../sensores/esp32_inferencia/modelos_esp32.h (+ _cfg.h)
#             ../../sensores/esp32_inferencia/vectores_prueba.h
#             salidas_esp32/  (métricas y modelos .keras)
# =====================================================================
set -e
cd "$(dirname "$0")"
DATOS="${1:-../../datos/datos_acelerometro.csv}"
if [ ! -f "$DATOS" ]; then
    echo "[ERROR] No existe el archivo de datos: $DATOS"; exit 1
fi
export TF_CPP_MIN_LOG_LEVEL=2

echo "=== Entrenando y exportando modelos para ESP32-S3 ==="
python3 05_entrenar_esp32.py "$DATOS"

# Verificación: el código C debe dar lo mismo que Python
if command -v gcc >/dev/null 2>&1 && command -v make >/dev/null 2>&1; then
    echo
    echo "=== Verificando el código C en este computador ==="
    make -s -C ../prueba_pc clean
    make -s -C ../prueba_pc
    ../prueba_pc/prueba_pc
else
    echo "(No hay gcc/make: omito la verificación en PC. Instala con: sudo apt install build-essential)"
fi
echo
echo "Siguiente paso: abrir ../../sensores/esp32_inferencia/esp32_inferencia.ino en Arduino IDE"
