"""
=====================================================================
 02 - CLASIFICADORES CON REDES NEURONALES: CNN, LSTM y STACKING
=====================================================================
Template para alumnos. Pensado para ejecutarse en una Raspberry Pi.

¿QUÉ HACE ESTE SCRIPT?
  Entrena TRES clasificadores sobre ventanas de aceleración (ax, ay, az):

  A) CNN  (red convolucional 2D)
     Las CNN trabajan con IMÁGENES. Por eso cada ventana se transforma
     en una imagen usando el "Gramian Angular Field" (GAF):
       - Cada eje (x, y, z) produce una imagen de TAM_IMG x TAM_IMG.
       - Las 3 imágenes se apilan como los canales R, G, B.
     Resultado: una ventana -> una imagen (TAM_IMG, TAM_IMG, 3).

  B) LSTM (red recurrente)
     Recibe la ventana tal cual, como secuencia temporal (TAM_VENTANA, 3).
     La LSTM "recuerda" lo que pasó antes en la secuencia.

  ¿QUÉ RECIBE CADA MODELO?
     - CNN      -> SOLO la imagen GAF de la ventana       (TAM_IMG, TAM_IMG, 3)
     - LSTM     -> SOLO la serie de tiempo de la ventana  (TAM_VENTANA, 3)
     - Stacking -> AMBAS a la vez (dos entradas)
     La imagen y la serie salen de la MISMA ventana de datos.

  C) STACKING (CNN + LSTM concatenadas)
     Se reutilizan la CNN y la LSTM ya entrenadas como extractores de
     características. Sus salidas internas (embeddings) se CONCATENAN
     y una pequeña red nueva aprende a combinarlas:

        imagen GAF ──> [CNN] ──> embedding CNN ──┐
                                                 ├─> Concatenar ─> Dense ─> clase
        secuencia ───> [LSTM] ─> embedding LSTM ─┘

SALIDAS (carpeta salidas_deep/)
  - Métricas: accuracy, precision, recall y F1 en train/val/test
    (comparacion_modelos.csv, metricas_modelos.png, f1_por_clase_mejor.png)
  - Matrices de confusión y curvas de entrenamiento
  - Imágenes GAF generadas: imagenes_gaf/<conjunto>/<clase>/*.png
    y todas juntas en imagenes_gaf.npz
  - Modelos .keras / .tflite y preprocesamiento.json

FORMATO DE ENTRADA
  El MISMO CSV o JSON del script 01: columnas ax, ay, az, label.
  Si el archivo no existe, se generan datos SINTÉTICOS para probar.

CÓMO EJECUTAR
  python3 02_clasificadores_deep.py
  python3 02_clasificadores_deep.py mis_datos.csv

DEPENDENCIAS
  pip install numpy pandas scikit-learn matplotlib tensorflow
  (En Raspberry Pi usar sistema operativo de 64 bits y Python 3.9-3.12)
=====================================================================
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =====================================================================
# 1. CONFIGURACIÓN  ->  ¡Modifica estos valores para tus experimentos!
# =====================================================================
RUTA_DATOS = sys.argv[1] if len(sys.argv) > 1 else "datos_acelerometro.csv"

# --- Ventana: define el trozo de señal que se convierte en UNA imagen ---
FS = 50               # Frecuencia de muestreo [Hz]
TAM_VENTANA = 100     # Muestras por ventana (100 / 50 Hz = 2 s de señal por imagen)
PASO = 50             # Desplazamiento entre ventanas (50 = 50 % de traslape)
PUREZA_MIN = 0.8      # % mínimo de la etiqueta mayoritaria dentro de la ventana
TAM_IMG = 32          # Lado de la imagen GAF en píxeles (32x32). Debe ser <= TAM_VENTANA.
                      # Más grande = más detalle, pero más lento en la Raspberry.

# --- Guardado de las imágenes generadas ---
GUARDAR_IMAGENES_PNG = True   # Una imagen .png por ventana (para mirarlas)
GUARDAR_IMAGENES_NPZ = True   # Todas en un archivo .npz (para reutilizarlas)

EPOCAS = 30           # Pasadas completas por los datos de entrenamiento
TAM_LOTE = 32         # Ventanas por paso de entrenamiento (batch size)
TASA_APRENDIZAJE = 1e-3
PACIENCIA = 6         # Early stopping: épocas sin mejorar antes de detenerse

# División de las ventanas (deben sumar 1.0):
#   ENTRENAMIENTO: la red aprende con estos datos.
#   VALIDACIÓN:    controla el early stopping y sirve para elegir el mejor modelo.
#   TEST:          se usa al final para medir el desempeño real.
PORC_TRAIN = 0.70
PORC_VAL = 0.15
PORC_TEST = 0.15
SEMILLA = 42

AJUSTE_FINO_STACKING = False  # True = también re-entrena CNN y LSTM dentro del stacking
EXPORTAR_TFLITE = True        # TFLite es más liviano para inferencia en Raspberry

CARPETA_SALIDA = Path("salidas_deep")

np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)


# =====================================================================
# 2. CARGA DE DATOS (igual que en el script 01)
# =====================================================================
ALIAS_COLUMNAS = {
    "ax": ["ax", "acc_x", "accel_x", "x", "acc x"],
    "ay": ["ay", "acc_y", "accel_y", "y", "acc y"],
    "az": ["az", "acc_z", "accel_z", "z", "acc z"],
    "label": ["label", "etiqueta", "clase", "class", "actividad", "activity"],
}


def normalizar_nombres(df):
    """Renombra las columnas del archivo a: ax, ay, az, label."""
    columnas_minus = {c.lower().strip(): c for c in df.columns}
    renombres = {}
    for nombre_final, alias in ALIAS_COLUMNAS.items():
        for a in alias:
            if a in columnas_minus:
                renombres[columnas_minus[a]] = nombre_final
                break
        else:
            raise ValueError(f"No encontré la columna '{nombre_final}'. "
                             f"Columnas del archivo: {list(df.columns)}")
    return df.rename(columns=renombres)[["ax", "ay", "az", "label"]]


def generar_datos_sinteticos(n_segmentos=60, seed=SEMILLA):
    """Crea datos falsos de 4 actividades para poder probar el código."""
    rng = np.random.default_rng(seed)
    actividades = {"quieto": (0.0, 0.02), "caminar": (2.0, 0.4),
                   "correr": (3.0, 1.2), "saltar": (1.2, 2.0)}
    filas = []
    for _ in range(n_segmentos):
        nombre = rng.choice(list(actividades))
        f, amp = actividades[nombre]
        n = rng.integers(5 * FS, 15 * FS)
        t = np.arange(n) / FS
        fase = rng.uniform(0, 2 * np.pi, 3)
        ax = amp * np.sin(2 * np.pi * f * t + fase[0])
        ay = -1 + amp * 0.7 * np.sin(2 * np.pi * f * t + fase[1])
        az = amp * 0.5 * np.sin(2 * np.pi * 2 * f * t + fase[2])
        datos = np.column_stack([ax, ay, az]) + rng.normal(0, 0.05, (n, 3))
        filas.append(pd.DataFrame({"ax": datos[:, 0], "ay": datos[:, 1],
                                   "az": datos[:, 2], "label": nombre}))
    return pd.concat(filas, ignore_index=True)


def cargar_datos(ruta):
    """Lee un CSV o JSON. Si no existe, usa datos sintéticos."""
    ruta = Path(ruta)
    if not ruta.exists():
        print(f"[AVISO] No existe '{ruta}'. Usando datos SINTÉTICOS de ejemplo.\n")
        return generar_datos_sinteticos()
    if ruta.suffix.lower() == ".csv":
        df = pd.read_csv(ruta)
    elif ruta.suffix.lower() == ".json":
        with open(ruta, encoding="utf-8") as f:
            contenido = json.load(f)
        if isinstance(contenido, dict):
            lista = next((v for v in contenido.values()
                          if isinstance(v, list) and v and isinstance(v[0], dict)), None)
            df = pd.DataFrame(lista if lista is not None else contenido)
        else:
            df = pd.DataFrame(contenido)
    else:
        raise ValueError("Formato no soportado. Usa .csv o .json")
    df = normalizar_nombres(df).dropna()
    print(f"Datos cargados desde '{ruta}': {len(df)} muestras")
    return df


def crear_ventanas(df, tam, paso):
    """Corta la señal en ventanas -> X (n, tam, 3), y (n,)"""
    senal = df[["ax", "ay", "az"]].to_numpy(dtype=np.float32)
    etiquetas = df["label"].astype(str).to_numpy()
    X, y = [], []
    for ini in range(0, len(df) - tam + 1, paso):
        valores, cuentas = np.unique(etiquetas[ini:ini + tam], return_counts=True)
        if cuentas.max() / tam < PUREZA_MIN:
            continue
        X.append(senal[ini:ini + tam])
        y.append(valores[cuentas.argmax()])
    return np.stack(X), np.array(y)


# =====================================================================
# 3. SEÑAL -> IMAGEN  (Gramian Angular Field, GAF)
# =====================================================================
def reducir_paa(senal, n_puntos):
    """
    PAA (Piecewise Aggregate Approximation): reduce la señal a n_puntos
    promediando tramos. Así la imagen queda de tamaño fijo y pequeño.
    """
    return np.array([trozo.mean() for trozo in np.array_split(senal, n_puntos)])


def ventana_a_imagen(ventana, limites, tam_img=TAM_IMG):
    """
    Convierte una ventana (TAM_VENTANA, 3) en imagen (tam_img, tam_img, 3).

    Pasos para cada eje:
      1) Reducir la señal a tam_img puntos (PAA).
      2) Escalar al rango [0, 1] usando el mín/máx GLOBAL del entrenamiento
         (si se escalara por ventana, "quieto" y "correr" se verían iguales).
         Se usa [0, 1] y no [-1, 1] porque en el centro de [-1, 1] el GAF
         es casi insensible y las señales suaves (ej. caminar) se pierden.
      3) Convertir cada valor a un ángulo: phi = arccos(x).
      4) GAF[i, j] = cos(phi_i + phi_j)  -> matriz que codifica cómo se
         relaciona cada instante con todos los demás.
    """
    canales = []
    for eje in range(3):
        s = reducir_paa(ventana[:, eje], tam_img)
        mn, mx = limites[eje]
        s = np.clip((s - mn) / (mx - mn + 1e-8), 0, 1)
        phi = np.arccos(s)
        canales.append(np.cos(phi[:, None] + phi[None, :]))
    return np.stack(canales, axis=-1).astype(np.float32)


def ventanas_a_imagenes(X, limites):
    return np.stack([ventana_a_imagen(v, limites) for v in X])


def guardar_ejemplos_imagenes(X_img, y_txt, ruta, n=4):
    """Guarda algunas imágenes GAF para ver cómo 've' la CNN cada actividad."""
    clases = np.unique(y_txt)[:n]
    fig, axes = plt.subplots(1, len(clases), figsize=(3 * len(clases), 3))
    for ax, clase in zip(np.atleast_1d(axes), clases):
        img = X_img[np.where(y_txt == clase)[0][0]]
        ax.imshow((img + 1) / 2)             # de [-1,1] a [0,1] para mostrar
        ax.set_title(clase)
        ax.axis("off")
    fig.suptitle("Imágenes GAF (R=x, G=y, B=z)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def guardar_todas_las_imagenes(conjuntos, clases):
    """
    Guarda TODAS las imágenes GAF generadas.
      conjuntos: {"train": (imagenes, y), "val": (...), "test": (...)}
    PNG -> salidas_deep/imagenes_gaf/<conjunto>/<clase>/ventana_00001.png
    NPZ -> salidas_deep/imagenes_gaf.npz  (se carga con np.load)
    Nota: el PNG es de TAM_IMG x TAM_IMG píxeles, exactamente lo que ve la CNN.
    """
    if GUARDAR_IMAGENES_PNG:
        carpeta = CARPETA_SALIDA / "imagenes_gaf"
        total = 0
        for nombre_conj, (imgs, y) in conjuntos.items():
            for i, (img, etiqueta) in enumerate(zip(imgs, y)):
                destino = carpeta / nombre_conj / clases[etiqueta]
                destino.mkdir(parents=True, exist_ok=True)
                # GAF está en [-1, 1]; para PNG se lleva a [0, 1]
                plt.imsave(destino / f"ventana_{i:05d}.png",
                           np.clip((img + 1) / 2, 0, 1))
                total += 1
        print(f"Imágenes PNG guardadas: {total} en '{carpeta}/'")

    if GUARDAR_IMAGENES_NPZ:
        datos = {}
        for nombre_conj, (imgs, y) in conjuntos.items():
            datos[f"X_{nombre_conj}"] = imgs
            datos[f"y_{nombre_conj}"] = y
        np.savez_compressed(CARPETA_SALIDA / "imagenes_gaf.npz",
                            clases=np.array(clases), **datos)
        print(f"Imágenes en NPZ: '{CARPETA_SALIDA / 'imagenes_gaf.npz'}'")


# =====================================================================
# 4. MODELOS
# =====================================================================
def crear_cnn(n_clases):
    """CNN 2D pequeña para imágenes GAF (TAM_IMG, TAM_IMG, 3)."""
    entrada = keras.Input(shape=(TAM_IMG, TAM_IMG, 3), name="imagen")
    x = entrada
    # Cada bloque: Convolución -> BatchNormalization -> ReLU -> MaxPooling
    # BatchNormalization estabiliza y acelera mucho el entrenamiento.
    # momentum=0.9 (en vez de 0.99) hace que sus estadísticas se actualicen
    # rápido, importante con datasets pequeños (pocos lotes por época).
    for filtros in (16, 32, 64):
        x = layers.Conv2D(filtros, 3, padding="same")(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu", name="embedding_cnn")(x)   # <- se usa en stacking
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="CNN")


def crear_lstm(n_clases):
    """LSTM de 2 capas para secuencias (TAM_VENTANA, 3)."""
    entrada = keras.Input(shape=(TAM_VENTANA, 3), name="secuencia")
    x = layers.LSTM(64, return_sequences=True)(entrada)  # devuelve toda la secuencia
    x = layers.LSTM(32)(x)                               # devuelve solo el último estado
    x = layers.Dense(32, activation="relu", name="embedding_lstm")(x)  # <- se usa en stacking
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model(entrada, salida, name="LSTM")


def crear_stacking(cnn, lstm, n_clases, ajuste_fino=False):
    """
    Une CNN y LSTM ya entrenadas concatenando sus embeddings.
    Si ajuste_fino=False, los pesos de CNN y LSTM quedan CONGELADOS
    y solo se entrena la nueva "cabeza" que combina ambas.
    """
    extractor_cnn = keras.Model(cnn.input, cnn.get_layer("embedding_cnn").output,
                                name="extractor_cnn")
    extractor_lstm = keras.Model(lstm.input, lstm.get_layer("embedding_lstm").output,
                                 name="extractor_lstm")
    extractor_cnn.trainable = ajuste_fino
    extractor_lstm.trainable = ajuste_fino

    entrada_img = keras.Input(shape=(TAM_IMG, TAM_IMG, 3), name="imagen")
    entrada_seq = keras.Input(shape=(TAM_VENTANA, 3), name="secuencia")

    combinado = layers.Concatenate(name="concatenacion")([
        extractor_cnn(entrada_img), extractor_lstm(entrada_seq)])   # 64 + 32 = 96
    x = layers.Dense(64, activation="relu")(combinado)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return keras.Model([entrada_img, entrada_seq], salida, name="Stacking_CNN_LSTM")


# =====================================================================
# 5. ENTRENAMIENTO Y EVALUACIÓN
# =====================================================================
def entrenar(modelo, X_tr, y_tr, X_val, y_val, lr=TASA_APRENDIZAJE):
    modelo.compile(optimizer=keras.optimizers.Adam(lr),
                   loss="sparse_categorical_crossentropy",   # etiquetas como enteros
                   metrics=["accuracy"])
    modelo.summary()
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA,
                                           restore_best_weights=True)
    t0 = time.perf_counter()
    hist = modelo.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                      epochs=EPOCAS, batch_size=TAM_LOTE,
                      callbacks=[parada], verbose=2)
    print(f"Tiempo de entrenamiento: {time.perf_counter() - t0:.1f} s\n")
    return hist


def calcular_metricas(y_real, y_pred, sufijo):
    """
    Métricas de clasificación (promedio 'macro' = todas las clases pesan igual):
      accuracy : % de ventanas bien clasificadas
      precision: de lo que el modelo dijo que era clase X, cuánto era X
      recall   : de todo lo que realmente era X, cuánto encontró el modelo
      f1       : equilibrio entre precision y recall (la métrica principal)
    """
    return {
        f"accuracy_{sufijo}": accuracy_score(y_real, y_pred),
        f"precision_{sufijo}": precision_score(y_real, y_pred, average="macro", zero_division=0),
        f"recall_{sufijo}": recall_score(y_real, y_pred, average="macro", zero_division=0),
        f"f1_{sufijo}": f1_score(y_real, y_pred, average="macro", zero_division=0),
    }


def evaluar(modelo, conjuntos, clases, nombre):
    """
    Evalúa un modelo en train, val y test.
      conjuntos: {"train": (X, y), "val": (X, y), "test": (X, y)}
    Devuelve una fila de métricas y las predicciones en test.
    """
    fila = {"modelo": nombre, "parametros": modelo.count_params()}
    for sufijo, (X, y) in conjuntos.items():
        t0 = time.perf_counter()
        y_pred = modelo.predict(X, verbose=0).argmax(axis=1)
        if sufijo == "test":
            fila["inferencia_ms_por_ventana"] = (time.perf_counter() - t0) / len(y) * 1000
            y_pred_test = y_pred
        fila.update(calcular_metricas(y, y_pred, sufijo))

    print(f"=== {nombre} ===  F1 train={fila['f1_train']:.3f}  "
          f"F1 val={fila['f1_val']:.3f}  F1 test={fila['f1_test']:.3f}  "
          f"inferencia={fila['inferencia_ms_por_ventana']:.2f} ms/ventana")
    y_test = conjuntos["test"][1]
    print(classification_report(y_test, y_pred_test, labels=range(len(clases)),
                                target_names=clases, zero_division=0))

    cm = confusion_matrix(y_test, y_pred_test, labels=range(len(clases)))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=clases).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matriz de confusión (test) - {nombre}")
    fig.tight_layout()
    fig.savefig(CARPETA_SALIDA / f"matriz_confusion_{nombre}.png", dpi=120)
    plt.close(fig)
    return fila, y_pred_test


def graficar_metricas(tabla, ruta):
    """
    Panel 1: accuracy, precision, recall y F1 de cada modelo en VALIDACIÓN.
    Panel 2: F1 en train / val / test. Si train es mucho mayor -> sobreajuste.
    """
    metricas = ["accuracy_val", "precision_val", "recall_val", "f1_val"]
    etiquetas = ["Accuracy", "Precision", "Recall", "F1"]
    modelos = tabla["modelo"].tolist()
    x = np.arange(len(modelos))
    ancho = 0.2

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for i, (m, et) in enumerate(zip(metricas, etiquetas)):
        barras = ax.bar(x + (i - 1.5) * ancho, tabla[m], ancho, label=et)
        if m == "f1_val":
            ax.bar_label(barras, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, modelos)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("valor (1 = perfecto)")
    ax.set_title("Métricas por modelo (validación)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ancho = 0.27
    for i, conj in enumerate(["train", "val", "test"]):
        barras = ax.bar(x + (i - 1) * ancho, tabla[f"f1_{conj}"], ancho, label=f"F1 {conj}")
        ax.bar_label(barras, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, modelos)
    ax.set_ylim(0, 1.08)
    ax.set_title("F1: entrenamiento vs validación vs test")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def graficar_f1_por_clase(y_test, y_pred, clases, nombre, ruta):
    """F1 de cada clase en TEST: muestra qué actividades cuestan más."""
    reporte = classification_report(y_test, y_pred, labels=range(len(clases)),
                                    target_names=clases, output_dict=True,
                                    zero_division=0)
    f1s = [reporte[c]["f1-score"] for c in clases]
    fig, ax = plt.subplots(figsize=(7, 4))
    barras = ax.bar(clases, f1s)
    ax.bar_label(barras, fmt="%.2f", padding=2)
    ax.axhline(reporte["macro avg"]["f1-score"], color="gray", ls="--",
               label=f"F1 macro = {reporte['macro avg']['f1-score']:.2f}")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1-score")
    ax.set_title(f"F1 por clase en TEST - {nombre}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def graficar_historial(historiales):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for nombre, h in historiales.items():
        axes[0].plot(h.history["val_loss"], label=nombre)
        axes[1].plot(h.history["val_accuracy"], label=nombre)
    axes[0].set_title("Pérdida en validación"); axes[0].set_xlabel("época")
    axes[1].set_title("Accuracy en validación"); axes[1].set_xlabel("época")
    for a in axes:
        a.legend()
    fig.tight_layout()
    fig.savefig(CARPETA_SALIDA / "curvas_entrenamiento.png", dpi=120)
    plt.close(fig)


def exportar_tflite(modelo, ruta):
    """Convierte a TensorFlow Lite: archivo más pequeño y rápido en Raspberry."""
    try:
        conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]       # cuantización dinámica
        # Las LSTM a veces necesitan operaciones extra de TensorFlow:
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                          tf.lite.OpsSet.SELECT_TF_OPS]
        ruta.write_bytes(conv.convert())
        print(f"  TFLite guardado: {ruta} ({ruta.stat().st_size / 1024:.0f} KB)")
    except Exception as e:                                     # noqa: BLE001
        print(f"  [AVISO] No se pudo exportar {ruta.name} a TFLite: {e}")


# =====================================================================
# 6. PROGRAMA PRINCIPAL
# =====================================================================
def main():
    CARPETA_SALIDA.mkdir(exist_ok=True)

    # --- 1) Datos y ventanas ---
    df = cargar_datos(RUTA_DATOS)
    X, y_txt = crear_ventanas(df, TAM_VENTANA, PASO)
    print(f"Ventanas: {X.shape}  (n_ventanas, muestras, ejes)")

    # Etiquetas de texto -> números (0, 1, 2, ...)
    codificador = LabelEncoder()
    y = codificador.fit_transform(y_txt)
    clases = list(codificador.classes_)
    print(f"Clases: {clases}\n")

    # --- 2) División train / val / test ---
    assert abs(PORC_TRAIN + PORC_VAL + PORC_TEST - 1) < 1e-6, "Los % deben sumar 1"
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=PORC_TEST,
                                              stratify=y, random_state=SEMILLA)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=PORC_VAL / (PORC_TRAIN + PORC_VAL),
        stratify=y_tr, random_state=SEMILLA)
    print(f"Ventanas -> train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}")

    # --- 3) Normalización (SOLO con estadísticas del entrenamiento) ---
    media = X_tr.reshape(-1, 3).mean(axis=0)
    desv = X_tr.reshape(-1, 3).std(axis=0) + 1e-8
    norm = lambda a: ((a - media) / desv).astype(np.float32)   # noqa: E731
    seq_tr, seq_val, seq_te = norm(X_tr), norm(X_val), norm(X_te)

    # --- 4) Ventanas -> imágenes GAF para la CNN ---
    limites = [(X_tr[:, :, e].min(), X_tr[:, :, e].max()) for e in range(3)]
    print("Transformando ventanas en imágenes GAF...")
    img_tr = ventanas_a_imagenes(X_tr, limites)
    img_val = ventanas_a_imagenes(X_val, limites)
    img_te = ventanas_a_imagenes(X_te, limites)
    print(f"Imágenes: {img_tr.shape}  (n, alto, ancho, canales)\n")
    guardar_ejemplos_imagenes(img_tr, codificador.inverse_transform(y_tr),
                              CARPETA_SALIDA / "ejemplos_gaf.png")
    guardar_todas_las_imagenes({"train": (img_tr, y_tr), "val": (img_val, y_val),
                                "test": (img_te, y_te)}, clases)
    print()

    n_clases = len(clases)
    resultados, predicciones, historiales = [], {}, {}

    def registrar(modelo, entradas, nombre):
        """entradas: {"train": X_tr, "val": X_val, "test": X_te} del modelo."""
        conj = {"train": (entradas["train"], y_tr), "val": (entradas["val"], y_val),
                "test": (entradas["test"], y_te)}
        fila, pred = evaluar(modelo, conj, clases, nombre)
        resultados.append(fila)
        predicciones[nombre] = pred

    # --- 5A) CNN ---
    print("#" * 60, "\n# MODELO A: CNN sobre imágenes GAF\n" + "#" * 60)
    cnn = crear_cnn(n_clases)
    historiales["CNN"] = entrenar(cnn, img_tr, y_tr, img_val, y_val)
    registrar(cnn, {"train": img_tr, "val": img_val, "test": img_te}, "CNN")

    # --- 5B) LSTM ---
    print("#" * 60, "\n# MODELO B: LSTM sobre secuencias\n" + "#" * 60)
    lstm = crear_lstm(n_clases)
    historiales["LSTM"] = entrenar(lstm, seq_tr, y_tr, seq_val, y_val)
    registrar(lstm, {"train": seq_tr, "val": seq_val, "test": seq_te}, "LSTM")

    # --- 5C) STACKING ---
    print("#" * 60, "\n# MODELO C: Stacking CNN + LSTM (concatenación)\n" + "#" * 60)
    stack = crear_stacking(cnn, lstm, n_clases, ajuste_fino=AJUSTE_FINO_STACKING)
    lr_stack = TASA_APRENDIZAJE / 10 if AJUSTE_FINO_STACKING else TASA_APRENDIZAJE
    historiales["Stacking"] = entrenar(stack, [img_tr, seq_tr], y_tr,
                                       [img_val, seq_val], y_val, lr=lr_stack)
    registrar(stack, {"train": [img_tr, seq_tr], "val": [img_val, seq_val],
                      "test": [img_te, seq_te]}, "Stacking")

    # --- 6) Comparación final ---
    # El mejor modelo se elige por F1 en VALIDACIÓN (no mirando el test)
    tabla = pd.DataFrame(resultados).sort_values("f1_val", ascending=False)
    print("\n=== COMPARACIÓN FINAL (ordenado por F1 en validación) ===")
    columnas = ["modelo", "accuracy_val", "precision_val", "recall_val", "f1_val",
                "f1_train", "f1_test", "inferencia_ms_por_ventana", "parametros"]
    print(tabla[columnas].to_string(index=False, float_format="%.4f"))
    tabla.to_csv(CARPETA_SALIDA / "comparacion_modelos.csv", index=False)

    mejor = tabla.iloc[0]
    print(f"\nMejor modelo (según validación): {mejor['modelo']}  ->  "
          f"TEST accuracy={mejor['accuracy_test']:.3f}  F1={mejor['f1_test']:.3f}")
    graficar_metricas(tabla, CARPETA_SALIDA / "metricas_modelos.png")
    graficar_f1_por_clase(y_te, predicciones[mejor["modelo"]], clases, mejor["modelo"],
                          CARPETA_SALIDA / "f1_por_clase_mejor.png")
    graficar_historial(historiales)

    # --- 7) Guardar modelos y parámetros de preprocesamiento ---
    # Sin estos parámetros NO se puede usar el modelo con datos nuevos.
    for nombre, m in [("cnn", cnn), ("lstm", lstm), ("stacking", stack)]:
        m.save(CARPETA_SALIDA / f"modelo_{nombre}.keras")
        if EXPORTAR_TFLITE:
            exportar_tflite(m, CARPETA_SALIDA / f"modelo_{nombre}.tflite")

    preproceso = {"clases": clases, "media": media.tolist(), "desv": desv.tolist(),
                  "limites_gaf": [[float(a), float(b)] for a, b in limites],
                  "TAM_VENTANA": TAM_VENTANA, "TAM_IMG": TAM_IMG, "FS": FS}
    with open(CARPETA_SALIDA / "preprocesamiento.json", "w", encoding="utf-8") as f:
        json.dump(preproceso, f, indent=2, ensure_ascii=False)
    print(f"\nTodo guardado en '{CARPETA_SALIDA}/'")

    # --- 8) Ejemplo: predecir UNA ventana nueva con el stacking ---
    ventana = X_te[0]
    img = ventana_a_imagen(ventana, limites)[None]       # [None] agrega dimensión de lote
    seq = norm(ventana)[None]
    prob = stack.predict([img, seq], verbose=0)[0]
    print(f"Ejemplo: predicción='{clases[prob.argmax()]}' "
          f"(confianza {prob.max():.2f}), real='{clases[y_te[0]]}'")


if __name__ == "__main__":
    main()
