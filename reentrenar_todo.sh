#!/usr/bin/env bash
# =====================================================================
#  [AGREGADO Tarea 2] Re-entrena TODO después de agregar muestras nuevas.
#  1) Poner los CSV nuevos (exportados desde el panel, 200 Hz) en datos/crudos/ con nombre
#     <sujeto>_<walk|jog|run|jump>[_n].csv   (ej. barruet_walk_2.csv)
#     Las muestras de OTROS grupos van en datos/externos/<grupo>/ (se alinean solas, ver agregar_externos.py)
#  2) ./reentrenar_todo.sh          (en el PC; tarda ~12 min)
#  Hace: convertir datos -> entrenar Raspberry (01,02,03) -> evaluación por sujeto (06)
#        -> entrenar ESP32 (05 + prueba_pc) -> copiar los .h al firmware ESP-IDF -> digest
# =====================================================================
set -e
cd "$(dirname "$0")"
(cd datos && python3 convertir_datos.py crudos datos_propios.csv)
# Muestras de otros grupos (datos/externos/): se alinean a nuestra orientación y se suman -> datos_todos.csv
# (en esta entrega faltan los CSV originales de mine_s02, así que se usa el datos_todos.csv incluido, que ya los tiene)
# (cd datos && python3 agregar_externos.py externos datos_propios.csv datos_todos.csv)
(cd entrenamiento/raspberry && ./entrenar.sh ../../datos/datos_todos.csv)
(cd entrenamiento/raspberry && python3 06_evaluacion_por_sujeto.py ../../datos/datos_todos.csv)
(cd entrenamiento/esp32 && ./entrenar.sh ../../datos/datos_todos.csv)
for f in modelos_esp32.h modelos_esp32_cfg.h vectores_prueba.h vectores_prueba_cfg.h; do
    cp sensores/esp32_inferencia/$f sensores/esp32_idf_tarea2/main/
done
if [ -f informe/generar_digest.py ]; then (cd informe && python3 generar_digest.py && (soffice --headless --convert-to pdf digest_IEEE_tarea2.docx >/dev/null 2>&1 || true)); fi
echo
echo "Listo. Ahora: copiar entrenamiento/raspberry/salidas_* a la Raspberry y volver a flashear el ESP32"
echo "(sensores/esp32_idf_tarea2/main/ ya tiene los .h nuevos)."
