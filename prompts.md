# Registro de prompts · TIC3 Tarea 2

**Grupo:** Benjamín Barrueto y Benjamín Pacheco **Herramientas:** Claude (Anthropic), usado como asistente dentro de un proyecto de claude.ai, y Gemini (Google), usado para validación de datos, compilación en ESP-IDF y pruebas en hardware.

Cada entrada tiene la etapa, el prompt completo (tal como lo escribimos), la herramienta y la decisión: **Usado** (se quedó tal cual), **Ajustado** (se usó con cambios) o **Descartado** (no se usó). Al final están las propuestas de la IA que descartamos y cómo revisamos lo generado.

---

## Parte A1 · Captura y datos

| \# | Etapa | Prompt completo | Herramienta | Decisión |
| --- | --- | --- | --- | --- |
| A1.1 | Inicio | Vale, mira, te explico un poco sobre una tarea que tenemos que hacer en TIC. Y acá te mando todos los archivos. El primero es el enunciado. Y también te mando en formato CSV cómo caminamos, saltamos, trotamos y corremos. Y entonces necesito que me ayudes a entrenar el modelo como lo pide la tarea. (adjuntos: enunciado y 8 CSV) | Claude | **Ajustado.** La IA hizo primero una versión propia; después la reemplazamos por el código del curso (E.1). |
| A1.2 | Montaje del sensor (RF3) | mi compañero tiene la Raspberry y la ESP. Igual intentemos avanzar y pasarselo a mi compañero. Y sobre dónde iba montado el acelerómetro, nosotros lo pusimos detrás, como en la lumbar. | Claude | **Usado.** Posición lumbar documentada en el digest (eje Y vertical). |
| A1.3 | Material del curso | Vale, acabo de subir la clase número 5 y la clase número 6 que son sobre ML y DL , para complementar en la tarea. | Claude | **Usado.** 50 Hz, ventanas de 100 muestras y 35 características, como en la clase 6. |
| A1.4 | Más datos de otros grupos | Oye tenemos más muestras de unos compañeros. Entonces esas muestras queremos agregarlas a lo nuestro. Entonces te paso muestra.zip. Y algo importante es que antes de hacer cambios hay que asegurarse de que estén con la misma orientación.(adjunto: Muestras.zip) | Claude | **Usado.** `datos/agregar_externos.py` revisa la orientación (gravedad y espectro al caminar) y rota cada sesión. 2 de 4 personas tenían el sensor girado 90°. Validación: F1 0,52–0,84 sin alinear → 0,88–0,92 alineado. |
| A1.5 | Criterio trotar/correr (RF3) | Sobre lo de Tiempo y memoria, eso es lo que faltaba. Y sobre el criterio trotar versus correr, una frase, la verdad es que no entendi. | Claude | **Ajustado.** Se midió en nuestras grabaciones (desv. de \|a\| 0,58–0,61 g al trotar y 0,75–0,95 g al correr). |
| A1.6 | Etiquetado desde la GUI (RF2) | Oye me gustaria comprobar si las RF están bien. Comprobemos cada una. | Claude | **Usado.** Al revisar RF2 se agregó en el panel el sujeto y la actividad, y el CSV exportado ahora trae `timestamp_ms, sujeto, ax, ay, az, label` y los parámetros de la sesión. |
| A1.7 | Validación de muestras CSV | Te mando los 8 archivos CSV de nuestras grabaciones (caminar, trotar, correr y saltar a 200 Hz con el BMI270 en la espalda baja) para revisar si sirven para entrenar, si hay archivos repetidos o problemas de frecuencia, y cómo agregar las columnas de sujeto y etiqueta. | Gemini | **Usado.** Se detectaron archivos duplicados en la primera subida, se regrabaron y se verificó 200 Hz exactos, 0 muestras perdidas y eje Y vertical consistente en ambos sujetos. |
| A1.8 | Criterio trotar/correr sin reentrenar | Tengo que completar en el digest el criterio para diferenciar trotar de correr. ¿Qué conviene más: cambiar algo en todo el proyecto y reentrenar, o hacer un análisis aparte en Python sobre las mismas muestras que ya usamos en la inferencia? | Gemini | **Usado.** Se descartó reentrenar para no alterar el firmware ya validado y se respaldó el criterio midiendo desviación estándar y frecuencia en los CSV existentes. |

## Parte A2 · Entrenamiento

| \# | Etapa | Prompt completo | Herramienta | Decisión |
| --- | --- | --- | --- | --- |
| E.1 | Código base del curso | Oye ahora te mando lo que un compa de otro grupo y nos explico (ya te pase el ML_TIC3 para que lo veas): Dentro de ML_TIC3. Raspberry y esp, también hay un aechivo llamado datos, en ese archivo tienen que estar todas tus miestarss con el mismo formato que tiene ese archivo. Dentro del archivo de la raspi estan los archivos inferencia y entrenamiento tienes que empezar con el entrenamiento. Ahí hay que correr es entrenar.sh. Ese va a entrenar los datos con los 6 tipos de IA que usamos (3 de machine learninf y 3 de deep learning). Con los resultados recién empiezas la inferencia (es con el código que está dentro de la carpeta inferencia). Todo lo que dije escribí es lo mismo con la carpeta espi, pero la esp te dará archivos .h en lugar de resultados normales, con esos .h tienes que utilizar el código que está en la inferencia de la misma carpeta y después tienes que flashear la esp con eso. | Claude | **Usado.** `convertir_datos.py` (200 Hz m/s² → 50 Hz g) y los `entrenar.sh` del curso sin cambiar su preprocesamiento. |
| E.2 | Ajustes tras la primera prueba | Oye mi compa ya esta probando y va funcionando de momento. y tenemos estas preguntas: cosas por cambiar, poner más muestras, probar todos los modelos, pedirle la inclusión de un estado quieto de manera digital (sin muestras). tambien falta igual si tu usaste el 100 por ciento de las muestras o solo el 70 como dijo el profe en clases y que habría que hacer para dejarlo así. | Claude | **Usado.** Se confirmó que los modelos se entrenan con el 70 % (70/15/15). «Quieto» por regla (desv. de \|a\| < 0,03 g). `reentrenar_todo.sh` para rehacer todo. |
| E.3 | Solo los 6 modelos (RF4, RF5) | oye y tambien tenemos 8 clasificadores, y en el enunciado de la tarea pide 6, en ML: SVM, Naive Bayes y Random Forest (script 01). y en DL: CNN sobre GAF, LSTM y CNN+LSTM (script 02). | Claude | **Usado.** Se quitaron KNN y Árbol de entrenamiento, servidor, panel y ESP32. Se aclaró que CNN+LSTM es el «Stacking» del script 02. |

## Parte A3 · Evaluación

| \# | Etapa | Prompt completo | Herramienta | Decisión |
| --- | --- | --- | --- | --- |
| V.1 | Evaluación por sujeto (RF6) | Agrega evaluacion_por_sujeto.py, porque los scripts 01 y 02 reparten al azar ventanas traslapadas. | Claude | **Usado.** Azar por bloques de 10 s y leave-one-subject-out (6 personas). |
| V.2 | Resultado raro de la CNN | Repite la CNN-GAF con otras semillas porque dio 0,73 en bloques. | Claude | **Usado.** Con otras 3 semillas dio 0,84–0,96; se informa como corrida desfavorable. |

## Parte B · Integración e inferencia (Raspberry y ESP32)

| \# | Etapa | Prompt completo | Herramienta | Decisión |
| --- | --- | --- | --- | --- |
| B.1 | Integración con la Tarea 1 (RF8–RF11) | ya ahora tengo todo, subi al contexto varios archivos: servidor.py, el panel HTML, que es como la interfaz gráfica. También FIFO-parser.c, el mismo pero .h, el main, y también los TCP clientes. | Claude | **Usado.** `servidor_tarea2.py` (inferencia en la Raspi, 1 predicción/s), `panel_tarea2.html` (lugar de inferencia, modelo activo) y `main.c` (inferencia en el ESP32, frames 7 y 8, comando `MODELO`). Probado por el grupo en el hardware. |
| B.2 | Compilación y particiones ESP-IDF | Copié los archivos del firmware de la Tarea 2 en `main/` del proyecto de la Tarea 1 y al abrir `menuconfig` y compilar me dio error de ruta en `build_fifo`, y después al actualizar con más muestras la partición `factory` quedó chica para el binario. ¿Cómo lo arreglo? | Gemini | **Usado.** Se limpió la carpeta `build_fifo`, se renombró el proyecto sin espacios y se creó `partitions.csv` con partición `factory` de 3 MB, logrando compilar y flashear el ESP32-S3 sin errores. |
| B.3 | Despliegue en Raspberry Pi | En la Raspberry tenía en `Documents/tic3` los archivos del servidor y del panel de la Tarea 1, y ahora pegué ahí mismo la carpeta `1_raspberry`. ¿Cómo instalo las dependencias, levanto el servidor nuevo y dónde deben quedar las muestras? | Gemini | **Usado.** Se instaló `requirements.txt` y se ejecutó `servidor_tarea2.py` desde `1_raspberry/inferencia/` respetando las rutas relativas a los modelos. |
| B.4 | Medición de tiempos y heap (RF12) | Tengo que medir los tiempos de inferencia y el heap libre de los 6 modelos en Raspberry Pi y en ESP32 desde el panel. ¿Se cargan de a uno, cuál es el valor del heap en la pantalla y afecta que el otro dispositivo quede con otro modelo seleccionado? | Gemini | **Usado.** Se midieron los 6 modelos uno por uno en Raspberry Pi y en ESP32, registrando tiempo en ms y heap libre/mínimo para completar la tabla comparativa. |

## Informe y defensa

| \# | Etapa | Prompt completo | Herramienta | Decisión |
| --- | --- | --- | --- | --- |
| D.1 | Digest IEEE (Nota 1) | arma el digest de 2 páginas desde los resultados. | Claude | **Ajustado.** Revisamos el texto y criterio trotar/correr, y redactamos las limitaciones en forma general. |
| D.2 | Guía de estudio | Oye al parecer esta listo, se comprobo y funciona bien. Ahora necesito que me hagas un archivo explicando cada tema para ir preparado. Tiene que estar completo y ordenado, ademas debes incluir preguntas especificas sobre de lo que podrian preguntar o conceptos/definiciones tambien, pon eso al final. | Claude | **Usado** para estudiar (no se entrega). |
| D.3 | Revisión final | Otra cosa es sobre una parte en el enunciado aparecía sobre elegir la Raspi o la ESP32. Eso no lo entendí muy bien, si me puedes explicar. También lo que vi es sobre los sensores. Hay una carpeta que se llama sensores y si me puedes explicar de esa carpeta. | Claude | **Usado.** Revisión etiquetado en la GUI (RF2) y este registro ordenado por partes. |

---

## Propuestas de la IA que descartamos

| Propuesta | Por qué se descartó |
| --- | --- |
| Firmware de inferencia del curso con MPU6050 | Nuestro hardware usa BMI270 y el sistema de la Tarea 1; se integró la inferencia en ese firmware. |
| KNN y Árbol de decisión (vienen en el script 01) | El enunciado pide exactamente 6 modelos. |
| Aumento de datos por rotación para las redes | Se prefirió sumar personas reales con la orientación alineada; queda como mejora. |
| Subir el repositorio a GitHub | La entrega es por zip al correo, igual que en la Tarea 1. |