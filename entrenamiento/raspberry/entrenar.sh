#!/usr/bin/env bash
# =====================================================================
#  Entrena TODOS los modelos para la Raspberry Pi (scripts 01, 02 y 03)
#  Uso:   ./entrenar.sh                          (dataset de ejemplo)
#         ./entrenar.sh ../../datos/mis_datos.csv
#  Resultado: salidas_clasicos/, salidas_deep/, salidas_regresion/
#  (los usa ../inferencia/04_inferencia_raspberry.py)
# =====================================================================
set -e
cd "$(dirname "$0")"
DATOS="${1:-../../datos/datos_acelerometro.csv}"
if [ ! -f "$DATOS" ]; then
    echo "[ERROR] No existe el archivo de datos: $DATOS"; exit 1
fi
export TF_CPP_MIN_LOG_LEVEL=2        # menos mensajes de TensorFlow

echo "=== 1/3  Clasificadores clásicos (ML) ==="
python3 01_clasificadores_clasicos.py "$DATOS"
echo
echo "=== 2/3  Clasificadores deep learning (CNN, LSTM, Stacking) ==="
python3 02_clasificadores_deep.py "$DATOS"
echo
echo "=== 3/3  Regresión LSTM ==="
python3 03_regresion_lstm.py "$DATOS"
echo
echo "Listo. Modelos en: salidas_clasicos/  salidas_deep/  salidas_regresion/"
echo "Siguiente paso:   cd ../inferencia && python3 04_inferencia_raspberry.py --fuente csv"
