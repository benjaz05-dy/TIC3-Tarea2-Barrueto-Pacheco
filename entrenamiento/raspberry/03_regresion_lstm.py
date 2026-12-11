"""
=====================================================================
 03 - REGRESIÓN CON LSTM SOBRE ACELERACIÓN TRIAXIAL
=====================================================================
Template para alumnos. Pensado para ejecutarse en una Raspberry Pi.

¿QUÉ ES REGRESIÓN?
  En clasificación la salida es una CATEGORÍA ("caminar", "correr").
  En regresión la salida es un NÚMERO CONTINUO (ej. 0.87 g).

¿QUÉ HACE ESTE SCRIPT?  Tiene dos modos (variable MODO):

  MODO = "pronostico"   (por defecto)
     Mira las últimas TAM_VENTANA muestras de ax, ay, az y PREDICE los
     valores de las próximas HORIZONTE muestras.
        [pasado: 100 muestras] ──LSTM──> [futuro: 10 muestras de ax, ay, az]

  MODO = "objetivo"
     Predice el valor de una columna numérica de tu archivo
     (COL_OBJETIVO, ej. "velocidad") al final de cada ventana.

  Además se compara contra un modelo "tonto" de referencia (baseline):
  en pronóstico, "el futuro será igual al último valor"; en objetivo,
  "siempre predigo el promedio". ¡La LSTM debe superarlo!

IMPORTANTE: en series de tiempo la división train/val/test se hace en
ORDEN CRONOLÓGICO (sin mezclar), para no "ver el futuro" al entrenar.

FORMATO DE ENTRADA
  CSV o JSON con columnas ax, ay, az, label (la etiqueta no se usa en
  modo "pronostico"). En modo "objetivo" debe existir COL_OBJETIVO.
  Si el archivo no existe, se generan datos SINTÉTICOS para probar.

CÓMO EJECUTAR
  python3 03_regresion_lstm.py
  python3 03_regresion_lstm.py mis_datos.csv

DEPENDENCIAS
  pip install numpy pandas scikit-learn matplotlib tensorflow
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

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =====================================================================
# 1. CONFIGURACIÓN  ->  ¡Modifica estos valores para tus experimentos!
# =====================================================================
RUTA_DATOS = sys.argv[1] if len(sys.argv) > 1 else "datos_acelerometro.csv"

MODO = "pronostico"     # "pronostico" o "objetivo"
COL_OBJETIVO = "velocidad"  # solo para MODO = "objetivo"

FS = 50                 # Frecuencia de muestreo [Hz]
TAM_VENTANA = 100       # Muestras del pasado que ve la LSTM (2 s)
HORIZONTE = 10          # Muestras futuras a predecir (0.2 s) - modo pronóstico
PASO = 5                # Desplazamiento entre ventanas

EPOCAS = 30
TAM_LOTE = 32
TASA_APRENDIZAJE = 1e-3
PACIENCIA = 6

PORC_TRAIN = 0.70       # Primer 70 % del tiempo -> entrenamiento
PORC_VAL = 0.15         # Siguiente 15 % -> validación  (el resto, 15 % -> prueba)
SEMILLA = 42
EXPORTAR_TFLITE = True

CARPETA_SALIDA = Path("salidas_regresion")
EJES = ["ax", "ay", "az"]

np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)


# =====================================================================
# 2. CARGA DE DATOS
# =====================================================================
ALIAS_COLUMNAS = {
    "ax": ["ax", "acc_x", "accel_x", "x", "acc x"],
    "ay": ["ay", "acc_y", "accel_y", "y", "acc y"],
    "az": ["az", "acc_z", "accel_z", "z", "acc z"],
    "label": ["label", "etiqueta", "clase", "class", "actividad", "activity"],
}


def normalizar_nombres(df):
    """Renombra columnas a ax, ay, az, label (label es opcional aquí)."""
    columnas_minus = {c.lower().strip(): c for c in df.columns}
    renombres = {}
    for nombre_final, alias in ALIAS_COLUMNAS.items():
        encontrado = next((columnas_minus[a] for a in alias if a in columnas_minus), None)
        if encontrado is not None:
            renombres[encontrado] = nombre_final
        elif nombre_final != "label":
            raise ValueError(f"No encontré la columna '{nombre_final}'. "
                             f"Columnas del archivo: {list(df.columns)}")
    return df.rename(columns=renombres)


def generar_datos_sinteticos(n_segmentos=60, seed=SEMILLA):
    """Datos falsos de 4 actividades + una columna 'velocidad' de ejemplo."""
    rng = np.random.default_rng(seed)
    # actividad: (frecuencia [Hz], amplitud [g], velocidad típica [m/s])
    actividades = {"quieto": (0.0, 0.02, 0.0), "caminar": (2.0, 0.4, 1.4),
                   "correr": (3.0, 1.2, 3.5), "saltar": (1.2, 2.0, 0.5)}
    filas = []
    for _ in range(n_segmentos):
        nombre = rng.choice(list(actividades))
        f, amp, vel = actividades[nombre]
        n = rng.integers(5 * FS, 15 * FS)
        t = np.arange(n) / FS
        fase = rng.uniform(0, 2 * np.pi, 3)
        ax = amp * np.sin(2 * np.pi * f * t + fase[0])
        ay = -1 + amp * 0.7 * np.sin(2 * np.pi * f * t + fase[1])
        az = amp * 0.5 * np.sin(2 * np.pi * 2 * f * t + fase[2])
        datos = np.column_stack([ax, ay, az]) + rng.normal(0, 0.05, (n, 3))
        velocidad = vel * rng.uniform(0.8, 1.2) + rng.normal(0, 0.05, n)
        filas.append(pd.DataFrame({"ax": datos[:, 0], "ay": datos[:, 1],
                                   "az": datos[:, 2], "label": nombre,
                                   "velocidad": velocidad}))
    return pd.concat(filas, ignore_index=True)


def cargar_datos(ruta):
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
    df = normalizar_nombres(df)
    print(f"Datos cargados desde '{ruta}': {len(df)} muestras")
    return df


# =====================================================================
# 3. DIVISIÓN CRONOLÓGICA Y VENTANAS
# =====================================================================
def dividir_cronologico(arr):
    """Corta la serie en 3 tramos de tiempo: train | val | test."""
    n = len(arr)
    i1, i2 = int(n * PORC_TRAIN), int(n * (PORC_TRAIN + PORC_VAL))
    return arr[:i1], arr[i1:i2], arr[i2:]


def ventanas_pronostico(serie):
    """
    serie: (n, 3) normalizada.
    X[i] = serie[i : i+TAM_VENTANA]                          (pasado)
    y[i] = serie[i+TAM_VENTANA : i+TAM_VENTANA+HORIZONTE]    (futuro)
    """
    X, y = [], []
    for ini in range(0, len(serie) - TAM_VENTANA - HORIZONTE + 1, PASO):
        fin = ini + TAM_VENTANA
        X.append(serie[ini:fin])
        y.append(serie[fin:fin + HORIZONTE])
    return np.array(X, np.float32), np.array(y, np.float32)   # y: (n, HORIZONTE, 3)


def ventanas_objetivo(serie, objetivo):
    """X[i] = ventana de aceleración; y[i] = objetivo en el último instante."""
    X, y = [], []
    for ini in range(0, len(serie) - TAM_VENTANA + 1, PASO):
        fin = ini + TAM_VENTANA
        X.append(serie[ini:fin])
        y.append(objetivo[fin - 1])
    return np.array(X, np.float32), np.array(y, np.float32).reshape(-1, 1)


# =====================================================================
# 4. MODELO
# =====================================================================
def crear_lstm_regresion(n_salidas):
    """
    LSTM de 2 capas. La última capa es Dense SIN activación (lineal):
    en regresión queremos cualquier número real, no probabilidades.
    """
    entrada = keras.Input(shape=(TAM_VENTANA, 3), name="secuencia")
    x = layers.LSTM(64, return_sequences=True)(entrada)
    x = layers.LSTM(32)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    salida = layers.Dense(n_salidas, activation=None, name="prediccion")(x)
    return keras.Model(entrada, salida, name="LSTM_Regresion")


# =====================================================================
# 5. MÉTRICAS Y GRÁFICOS
# =====================================================================
def metricas(y_real, y_pred, nombre):
    """MAE: error promedio | RMSE: castiga más errores grandes | R²: 1 = perfecto."""
    mae = mean_absolute_error(y_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    r2 = r2_score(y_real, y_pred)
    print(f"  {nombre:<22} MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return {"modelo": nombre, "MAE": mae, "RMSE": rmse, "R2": r2}


def graficar_pronostico(X_real, y_real, y_pred, ruta, n_ejemplo=0):
    """Muestra pasado + futuro real + futuro predicho para cada eje."""
    t_pasado = np.arange(TAM_VENTANA)
    t_futuro = np.arange(TAM_VENTANA, TAM_VENTANA + HORIZONTE)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for e, ax in enumerate(axes):
        ax.plot(t_pasado, X_real[n_ejemplo, :, e], color="gray", label="pasado")
        ax.plot(t_futuro, y_real[n_ejemplo, :, e], "g-o", ms=3, label="futuro real")
        ax.plot(t_futuro, y_pred[n_ejemplo, :, e], "r--x", ms=4, label="predicción LSTM")
        ax.set_ylabel(EJES[e] + " [g]")
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("muestra")
    fig.suptitle("Pronóstico LSTM")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def graficar_objetivo(y_real, y_pred, ruta):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(y_real, label="real")
    axes[0].plot(y_pred, label="predicción", alpha=0.8)
    axes[0].set_title(f"{COL_OBJETIVO} en el tiempo (test)")
    axes[0].legend()
    axes[1].scatter(y_real, y_pred, s=8, alpha=0.5)
    lim = [min(y_real.min(), y_pred.min()), max(y_real.max(), y_pred.max())]
    axes[1].plot(lim, lim, "k--", label="predicción perfecta")
    axes[1].set_xlabel("real"); axes[1].set_ylabel("predicción")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def graficar_historial(hist, ruta):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist.history["loss"], label="entrenamiento")
    ax.plot(hist.history["val_loss"], label="validación")
    ax.set_xlabel("época"); ax.set_ylabel("MSE (normalizado)")
    ax.set_title("Curva de aprendizaje")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def exportar_tflite(modelo, ruta):
    try:
        conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                          tf.lite.OpsSet.SELECT_TF_OPS]
        ruta.write_bytes(conv.convert())
        print(f"TFLite guardado: {ruta} ({ruta.stat().st_size / 1024:.0f} KB)")
    except Exception as e:                                     # noqa: BLE001
        print(f"[AVISO] No se pudo exportar a TFLite: {e}")


# =====================================================================
# 6. PROGRAMA PRINCIPAL
# =====================================================================
def main():
    CARPETA_SALIDA.mkdir(exist_ok=True)
    df = cargar_datos(RUTA_DATOS)

    # --- 1) División cronológica de la serie ---
    senal = df[EJES].to_numpy(np.float32)
    s_tr, s_val, s_te = dividir_cronologico(senal)

    # --- 2) Normalización con estadísticas SOLO de entrenamiento ---
    media, desv = s_tr.mean(axis=0), s_tr.std(axis=0) + 1e-8
    norm = lambda a: (a - media) / desv           # noqa: E731
    desnorm = lambda a: a * desv + media          # noqa: E731
    s_tr, s_val, s_te = norm(s_tr), norm(s_val), norm(s_te)

    # --- 3) Ventanas según el modo ---
    if MODO == "pronostico":
        X_tr, y_tr = ventanas_pronostico(s_tr)
        X_val, y_val = ventanas_pronostico(s_val)
        X_te, y_te = ventanas_pronostico(s_te)
        forma_y = (HORIZONTE, 3)
        print(f"Pronóstico: {TAM_VENTANA} muestras pasadas -> {HORIZONTE} futuras")
    elif MODO == "objetivo":
        if COL_OBJETIVO not in df.columns:
            raise ValueError(f"No existe la columna '{COL_OBJETIVO}' en los datos.")
        obj = df[COL_OBJETIVO].to_numpy(np.float32)
        o_tr, o_val, o_te = dividir_cronologico(obj)
        o_media, o_desv = o_tr.mean(), o_tr.std() + 1e-8
        X_tr, y_tr = ventanas_objetivo(s_tr, (o_tr - o_media) / o_desv)
        X_val, y_val = ventanas_objetivo(s_val, (o_val - o_media) / o_desv)
        X_te, y_te = ventanas_objetivo(s_te, (o_te - o_media) / o_desv)
        forma_y = (1,)
        print(f"Objetivo: predecir '{COL_OBJETIVO}' a partir de {TAM_VENTANA} muestras")
    else:
        raise ValueError("MODO debe ser 'pronostico' u 'objetivo'")

    print(f"Ventanas -> train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}\n")
    n_salidas = int(np.prod(forma_y))

    # --- 4) Modelo y entrenamiento ---
    modelo = crear_lstm_regresion(n_salidas)
    modelo.compile(optimizer=keras.optimizers.Adam(TASA_APRENDIZAJE),
                   loss="mse",            # error cuadrático medio
                   metrics=["mae"])       # error absoluto medio
    modelo.summary()

    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA,
                                           restore_best_weights=True)
    t0 = time.perf_counter()
    hist = modelo.fit(X_tr, y_tr.reshape(len(y_tr), -1),
                      validation_data=(X_val, y_val.reshape(len(y_val), -1)),
                      epochs=EPOCAS, batch_size=TAM_LOTE,
                      callbacks=[parada], verbose=2)
    print(f"Tiempo de entrenamiento: {time.perf_counter() - t0:.1f} s\n")
    graficar_historial(hist, CARPETA_SALIDA / "curva_aprendizaje.png")

    # --- 5) Predicción en test (volviendo a unidades reales) ---
    t0 = time.perf_counter()
    pred = modelo.predict(X_te, verbose=0).reshape(len(X_te), *forma_y)
    t_ms = (time.perf_counter() - t0) / len(X_te) * 1000

    print("=== RESULTADOS EN TEST (unidades reales) ===")
    if MODO == "pronostico":
        y_real, y_pred = desnorm(y_te), desnorm(pred)
        # Baseline de persistencia: repetir el último valor observado
        y_base = np.repeat(desnorm(X_te[:, -1:, :]), HORIZONTE, axis=1)
        res = [metricas(y_real.reshape(-1, 3), y_pred.reshape(-1, 3), "LSTM"),
               metricas(y_real.reshape(-1, 3), y_base.reshape(-1, 3), "Baseline (persistencia)")]
        print("\nError por eje (MAE de la LSTM):")
        for e, eje in enumerate(EJES):
            print(f"  {eje}: {mean_absolute_error(y_real[..., e].ravel(), y_pred[..., e].ravel()):.4f} g")
        graficar_pronostico(desnorm(X_te), y_real, y_pred,
                            CARPETA_SALIDA / "ejemplo_pronostico.png")
    else:
        y_real = y_te.ravel() * o_desv + o_media
        y_pred = pred.ravel() * o_desv + o_media
        y_base = np.full_like(y_real, o_media)   # siempre predice el promedio
        res = [metricas(y_real, y_pred, "LSTM"),
               metricas(y_real, y_base, "Baseline (promedio)")]
        graficar_objetivo(y_real, y_pred, CARPETA_SALIDA / "prediccion_objetivo.png")

    print(f"\nInferencia: {t_ms:.2f} ms por ventana")
    pd.DataFrame(res).to_csv(CARPETA_SALIDA / "metricas.csv", index=False)

    # --- 6) Guardar modelo y parámetros de normalización ---
    modelo.save(CARPETA_SALIDA / "modelo_lstm_regresion.keras")
    if EXPORTAR_TFLITE:
        exportar_tflite(modelo, CARPETA_SALIDA / "modelo_lstm_regresion.tflite")
    preproceso = {"MODO": MODO, "media": media.tolist(), "desv": desv.tolist(),
                  "TAM_VENTANA": TAM_VENTANA, "HORIZONTE": HORIZONTE, "FS": FS}
    if MODO == "objetivo":
        preproceso.update({"COL_OBJETIVO": COL_OBJETIVO,
                           "obj_media": float(o_media), "obj_desv": float(o_desv)})
    with open(CARPETA_SALIDA / "preprocesamiento.json", "w", encoding="utf-8") as f:
        json.dump(preproceso, f, indent=2, ensure_ascii=False)
    print(f"Todo guardado en '{CARPETA_SALIDA}/'")


if __name__ == "__main__":
    main()
