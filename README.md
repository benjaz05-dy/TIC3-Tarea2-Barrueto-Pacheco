# TIC3 · Tarea 2 · Reconocimiento de actividad física con BMI270

**Grupo:** Benjamín Barrueto y Benjamín Pacheco

Clasificación de caminar, trotar, correr y saltar (+ «quieto» por regla) con un BMI270 en la zona lumbar,
6 modelos (SVM, Naive Bayes, Random Forest, CNN sobre GAF, LSTM y CNN+LSTM), inferencia en la Raspberry Pi
y dentro del ESP32-S3, con una predicción por segundo en el panel web.

## Estructura

| Carpeta | Contenido |
|---|---|
| `datos/` | CSV crudos propios (`crudos/`), muestras de otros grupos (`externos/`), scripts de conversión y alineación, datasets finales |
| `entrenamiento/raspberry/` | Scripts 01 (SVM, NB, RF), 02 (CNN-GAF, LSTM, CNN+LSTM), 03 y 06 (evaluación al azar por bloques y por sujeto); modelos entrenados en `salidas_*` |
| `entrenamiento/esp32/` | Script 05: modelos reducidos exportados a C (`.h`) |
| `entrenamiento/prueba_pc/` | Verificación C vs Python (0 discrepancias) |
| `inferencia/raspberry/` | `servidor_tarea2.py` (servidor Tarea 1 + inferencia), `panel_tarea2.html` (GUI), `04_inferencia_raspberry.py` |
| `sensores/esp32_idf_tarea2/` | Firmware ESP-IDF: lectura del BMI270 (FIFO), envío TCP y inferencia en el ESP32 |
| `sensores/esp32_inferencia/` | Biblioteca C de inferencia del curso (la usa `prueba_pc`) y sketch Arduino de referencia |
| `informe/` | Digest IEEE (2 páginas, PDF) |
| `presentacion/` | PPT de la defensa |
| `prompts.md` | Registro de prompts usados con IA |

## Cómo ejecutar

```bash
pip install -r requirements_raspberry.txt -r requirements_esp32.txt
./reentrenar_todo.sh                     # convierte datos, entrena todo, evalúa, exporta a C y rehace el digest
cd inferencia/raspberry && python3 servidor_tarea2.py   # panel en http://127.0.0.1:8080
```

Firmware: abrir `sensores/esp32_idf_tarea2` con ESP-IDF (`idf.py build flash monitor`).
Configurar WiFi e IP de la Raspberry en `main/tcp_cliente.c`.

## Tabla de los 6 modelos

| Modelo | F1 al azar | F1 por sujeto | Raspberry (ms) | ESP32 (ms) | ESP32 flash (kB) |
|---|---|---|---|---|---|
| SVM (RBF) | 0,990 | 0,895 | 4,3 | 5,0 | 33,0 |
| Naive Bayes | 0,931 | 0,886 | 6,3 | 5,9 | 1,1 |
| Random Forest | 0,982 | 0,920 | 25,5 | 3,6 | 27,6 |
| CNN-GAF | 0,943 | 0,880 | 2,1 | 33,5 | 28,2 |
| LSTM | 0,984 | 0,858 | 11,5 | 37,0 | 20,3 |
| CNN+LSTM | 0,992 | 0,899 | 14,6 | 75,0 | 6,6 |

F1 macro en test. Tiempos por inferencia medidos en el panel. Heap libre del ESP32: ≈183–187 kB
(mínimo 92,6 kB), igual con los 6 modelos porque van en flash. Todos quedan muy por debajo de 1 s
(1 predicción por segundo).

**Por qué el Random Forest tarda más en la Raspberry (25,5 ms) que en el ESP32 (3,6 ms).** No es que el ESP32
sea más rápido: son dos modelos distintos y dos formas de ejecutarlos.
- En la Raspberry corre el RF completo de scikit-learn: 100 árboles de hasta 15 niveles (≈10 500 nodos). Además
  quedó con `n_jobs=-1`, así que para clasificar **una sola ventana** scikit-learn reparte los 100 árboles entre
  hilos, y crear y sincronizar esos hilos cuesta más que recorrer los árboles. Medido en PC: 34 ms con
  `n_jobs=-1` contra 4 ms con `n_jobs=1` para la misma ventana.
- En el ESP32 corre la versión reducida (20 árboles de profundidad 6) compilada en C, sin intérprete ni hilos.

Mejora pendiente: fijar `n_jobs=1` al cargar el modelo para inferencia. El tiempo de la tabla es el que se midió en la demo, antes de ese cambio. No se volvió a medir en la Raspberry porque el equipamiento ya se había devuelto. Con las redes pasa lo esperado: la Raspberry es 5–16 veces más rápida que el
ESP32 (CNN-GAF 2,1 frente a 33,5 ms; CNN+LSTM 14,6 frente a 75 ms).

## Decisiones técnicas principales

| Decisión | Valor |
|---|---|
| Frecuencia | Captura a 200 Hz (±8 g); entrenamiento e inferencia a 50 Hz (promedio de 4) |
| Ventana | N = fₛ·T = 50·2 = 100 muestras, paso 50 (50 % traslape) → 1 predicción/s |
| Preparación | Recorte 3 s por sesión, pureza ≥ 80 %, escalado/normalización solo con train |
| Orientación | Y vertical, X lateral, Z adelante-atrás; datos externos rotados a nuestra gravedad |
| Partición | 70/15/15 estratificada; además bloques de 10 s y por sujeto (LOSO) |
| Modelo por defecto | Random Forest (mejor F1 por sujeto: 0,92) |
| Quieto | Desviación de \|a\| en la ventana < 0,03 g |

Detalle completo en el digest (`informe/`).

> Por el límite de 25 MB de la entrega no se incluyen los CSV originales de una de las 4 personas externas
> (`mine_s02`, ≈9 MB) ni los archivos fuente del digest. Sus muestras, ya alineadas, siguen en `datos/datos_todos.csv`,
> que es el archivo que usan los scripts. Por eso `reentrenar_todo.sh` usa ese archivo tal como viene.
