# Firmware Tarea 2 (ESP-IDF): el de la Tarea 1 + inferencia en el ESP32

Es el mismo proyecto de la Tarea 1 (main.c con el FIFO del BMI270, tcp_cliente.c, fifo_parser.c) con lo
siguiente agregado en `main.c` (buscar "Tarea 2" / "[AGREGADO]"):

- Las muestras del FIFO (200 Hz, ±8 g) se pasan a g, se promedian de a 4 (50 Hz, como el dataset) y cada
  1 s se clasifica la ventana de 2 s con el **modelo activo** (motor C del curso: `ml_inferencia.c` + `modelos_esp32.h`).
- Comandos nuevos desde la Raspberry: `START 200 ESP32` (inferencia en el ESP32), `MODELO <NB|RF|SVM|CNN|LSTM|STACKING>`
  (queda guardado en flash/NVS) y `MODELO?`. `START <hz>` funciona igual que antes.
- Frames nuevos: tipo 7 = predicción `{"clase","conf","t_us","modelo"}` y tipo 8 = modelo activo y memoria libre.
- Al arrancar corre la **autoprueba C vs Python** del curso (monitor serie: debe decir 0 discrepancias).
- `ENVIAR_MUESTRAS_EN_MODO_ESP32`: en 1 manda también las muestras para graficar la señal. En 0 manda solo
  clase, confianza y tiempo (RF9 al pie de la letra).

## Compilar
Opción A, la más simple: copiar TODOS los archivos de `main/` a la carpeta `main/` de su proyecto de la Tarea 1
(reemplazan main.c) y usar el `main/CMakeLists.txt` de aquí, o agregar `ml_inferencia.c` y `ml_autoprueba.c` a sus SRCS.
Opción B: usar esta carpeta como proyecto: `idf.py set-target esp32s3 && idf.py build flash monitor`.

Importante: `sdkconfig.defaults` y `partitions.csv` traen la configuración con la que se compiló el firmware
cargado en la placa y se midieron los tiempos: ESP32-S3 a 240 MHz, optimización por rendimiento (-O2),
flash de 4 MB y partición de app de 3 MB (con la de 1 MB por defecto no cabe). Si ya existe un `sdkconfig`
de antes, borrarlo para que se apliquen.

Si se vuelven a entrenar los modelos (`entrenamiento/esp32/entrenar.sh`), copiar de nuevo
`modelos_esp32.h`, `modelos_esp32_cfg.h`, `vectores_prueba.h` y `vectores_prueba_cfg.h` desde
`sensores/esp32_inferencia/` a `main/`.
