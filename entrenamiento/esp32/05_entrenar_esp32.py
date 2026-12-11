"""
=====================================================================
 05 - ENTRENAR MODELOS PARA ESP32-S3 Y EXPORTARLOS A CÓDIGO C
=====================================================================
Un microcontrolador NO puede ejecutar scikit-learn ni TensorFlow.
Este script:
  1. Usa EXACTAMENTE el mismo preprocesamiento de los scripts 01, 02 y 03
     (ventanas, características, imágenes GAF, normalización).
  2. Entrena versiones REDUCIDAS de cada modelo, pensadas para un
     ESP32-S3 (512 KB de RAM, FPU de 32 bits a 240 MHz):
        Clásicos : Naive Bayes, Random Forest (pocos árboles) y SVM RBF
                   [Tarea 2: se quitaron Árbol y KNN para dejar los 6 modelos del enunciado]
        Redes    : CNN-GAF mini, LSTM mini, Stacking mini
        Regresión: LSTM mini de pronóstico (100 muestras -> 10 futuras)
  3. EXPORTA todos los parámetros (pesos, umbrales, vectores de soporte,
     medias, desviaciones...) como arreglos C en un archivo .h
  4. Genera VECTORES DE PRUEBA (ventanas reales + la respuesta que dio
     Python) para comprobar que el código C da el MISMO resultado,
     tanto en el PC (prueba_pc/) como en el propio ESP32 al arrancar.

ARCHIVOS GENERADOS
  ../../sensores/esp32_inferencia/modelos_esp32.h   <- parámetros de todos los modelos
  ../../sensores/esp32_inferencia/vectores_prueba.h <- datos para la autoprueba
  salidas_esp32/comparacion_esp32.csv, *.keras, preprocesamiento_esp32.json

CÓMO EJECUTAR (desde entrenamiento/esp32/)
  ./entrenar.sh                       # usa ../../datos/datos_acelerometro.csv
  ./entrenar.sh ../../datos/mis_datos.csv

DEPENDENCIAS
  pip install numpy pandas scikit-learn matplotlib tensorflow
=====================================================================
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# =====================================================================
# 1. CONFIGURACIÓN
# =====================================================================
DIR = Path(__file__).resolve().parent                        # entrenamiento/esp32
RAIZ = DIR.parent.parent                                      # carpeta principal del proyecto
RUTA_DATOS = sys.argv[1] if len(sys.argv) > 1 else str(RAIZ / "datos" / "datos_acelerometro.csv")
# Se reutiliza el preprocesamiento de los scripts de entrenamiento de la Raspberry
CARPETA_SCRIPTS_RPI = RAIZ / "entrenamiento" / "raspberry"
CARPETA_SALIDA = DIR / "salidas_esp32"                        # modelos .keras, métricas
CARPETA_C = RAIZ / "sensores" / "esp32_inferencia"     # carpeta del sketch de Arduino

SEMILLA = 42
PORC_TRAIN, PORC_VAL, PORC_TEST = 0.70, 0.15, 0.15

# --- Tamaño de los modelos para el microcontrolador ---
# (Compara con los del script 02: CNN 16/32/64, LSTM 64+32)
CNN_FILTROS = (8, 16, 32)     # 3 bloques Conv-BN-ReLU-MaxPool (el código C asume 3)
CNN_EMB = 32                  # neuronas de la capa "embedding_cnn"
LSTM_UNIDADES = 32            # UNA sola capa LSTM
LSTM_EMB = 16                 # neuronas de la capa "embedding_lstm"
STACK_DENSA = 32
REG_UNIDADES = 32             # LSTM de regresión
REG_DENSA = 32

RF_ARBOLES, RF_PROFUNDIDAD = 20, 6       # Random Forest pequeño

EPOCAS, TAM_LOTE, LR, PACIENCIA = 40, 32, 1e-3, 8

np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)
keras.utils.set_random_seed(SEMILLA)


# =====================================================================
# 2. REUTILIZAR EL PREPROCESAMIENTO DE LOS SCRIPTS 01, 02 Y 03
# =====================================================================
def importar_script(nombre):
    ruta = CARPETA_SCRIPTS_RPI / nombre
    argv = sys.argv
    sys.argv = [str(ruta), RUTA_DATOS]
    spec = importlib.util.spec_from_file_location("m_" + ruta.stem, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    sys.argv = argv
    return modulo


s01 = importar_script("01_clasificadores_clasicos.py")
s02 = importar_script("02_clasificadores_deep.py")
s03 = importar_script("03_regresion_lstm.py")

FS, TAM_VENTANA, PASO = s01.FS, s01.TAM_VENTANA, s01.PASO
TAM_IMG = s02.TAM_IMG
HORIZONTE = s03.HORIZONTE

# El código C calcula estas 35 características en este orden.
# Si cambias extraer_caracteristicas() en el script 01, debes cambiar
# también ml_caracteristicas() en ml_inferencia.c.
FEATURES_C = [f"{c}_{m}" for c in ("x", "y", "z", "mag")
              for m in ("media", "std", "min", "max", "rango", "rms", "frec_dom", "energia")]
FEATURES_C += ["corr_xy", "corr_xz", "corr_yz"]


# =====================================================================
# 3. EXPORTACIÓN A C
# =====================================================================
class ArchivoC:
    """Acumula #defines y arreglos y los escribe como un header C."""

    def __init__(self, titulo):
        self.lineas = [f"/* {titulo}", " * ARCHIVO GENERADO AUTOMÁTICAMENTE por 05_entrenar_esp32.py",
                       " * ¡No editar a mano! Vuelve a ejecutar el script para regenerarlo. */", ""]
        self.bytes_total = 0
        self.defines = []

    def comentario(self, texto):
        self.lineas += ["", f"/* ---- {texto} ---- */"]

    def define(self, nombre, valor):
        # Los #define van a un header aparte (_cfg.h) para que el sketch
        # conozca los tamaños sin incluir todos los pesos.
        self.defines.append(f"#define {nombre} {valor}")

    def arreglo(self, nombre, datos, tipo="float"):
        datos = np.asarray(datos).ravel()
        if tipo == "float":
            vals = [f"{float(v):.9g}f" for v in datos]
            vals = [v if ("." in v or "e" in v or "inf" in v or "nan" in v) else v[:-1] + ".0f"
                    for v in vals]
            self.bytes_total += 4 * len(datos)
        else:
            vals = [str(int(v)) for v in datos]
            self.bytes_total += {"int16_t": 2, "uint8_t": 1, "int8_t": 1}.get(tipo, 4) * len(datos)
        filas = [", ".join(vals[i:i + 8]) for i in range(0, len(vals), 8)]
        self.lineas.append(f"static const {tipo} {nombre}[{len(datos)}] = {{")
        self.lineas += ["    " + f + "," for f in filas]
        self.lineas.append("};")

    def guardar(self, ruta, guarda):
        ruta_cfg = ruta.with_name(ruta.stem + "_cfg.h")
        cfg = [f"#ifndef {guarda}_CFG", f"#define {guarda}_CFG", "",
               "/* Tamaños y constantes (generado por 05_entrenar_esp32.py) */", ""]
        cfg += self.defines + ["", f"#endif", ""]
        ruta_cfg.write_text("\n".join(cfg), encoding="utf-8")
        texto = [f"#ifndef {guarda}", f"#define {guarda}", "", "#include <stdint.h>",
                 f'#include "{ruta_cfg.name}"', ""]
        texto += self.lineas + ["", f"#endif /* {guarda} */", ""]
        ruta.write_text("\n".join(texto), encoding="utf-8")


def plegar_batchnorm(conv, bn):
    """
    Fusiona Conv2D + BatchNormalization en una sola convolución:
        y = gamma * (conv(x) - media) / sqrt(var + eps) + beta
    => w' = w * g,  b' = (b - media) * g + beta,  con g = gamma / sqrt(var + eps)
    Así el microcontrolador hace una operación menos por capa.
    """
    w, b = conv.get_weights()
    gamma, beta, media, var = bn.get_weights()
    g = gamma / np.sqrt(var + bn.epsilon)
    return w * g, (b - media) * g + beta


def exportar_arbol(hc, prefijo, arbol, n_clases):
    """Árbol de decisión: arreglos paralelos con un nodo por posición."""
    t = arbol.tree_
    hojas = t.children_left == -1
    valor = t.value[:, 0, :]
    valor = valor / valor.sum(axis=1, keepdims=True)          # probabilidades por hoja
    hc.arreglo(f"{prefijo}_FEATURE", np.where(hojas, -1, t.feature), "int16_t")
    hc.arreglo(f"{prefijo}_UMBRAL", np.where(hojas, 0, t.threshold))
    hc.arreglo(f"{prefijo}_IZQ", np.where(hojas, -1, t.children_left), "int16_t")
    hc.arreglo(f"{prefijo}_DER", np.where(hojas, -1, t.children_right), "int16_t")
    return valor, t.node_count


# =====================================================================
# 4. MODELOS DE RED REDUCIDOS
# =====================================================================
def crear_cnn_mini(n_clases):
    entrada = keras.Input(shape=(TAM_IMG, TAM_IMG, 3), name="imagen")
    x = entrada
    for i, f in enumerate(CNN_FILTROS):
        x = layers.Conv2D(f, 3, padding="same", name=f"conv{i}")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"bn{i}")(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(CNN_EMB, activation="relu", name="embedding_cnn")(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax", name="salida_cnn")(x)
    return keras.Model(entrada, salida, name="CNN_mini")


def crear_lstm_mini(n_clases):
    entrada = keras.Input(shape=(TAM_VENTANA, 3), name="secuencia")
    x = layers.LSTM(LSTM_UNIDADES, name="lstm")(entrada)
    x = layers.Dense(LSTM_EMB, activation="relu", name="embedding_lstm")(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax", name="salida_lstm")(x)
    return keras.Model(entrada, salida, name="LSTM_mini")


def crear_stacking_mini(cnn, lstm, n_clases):
    """Extractores CONGELADOS: así en C se reutilizan los embeddings ya calculados."""
    ext_cnn = keras.Model(cnn.input, cnn.get_layer("embedding_cnn").output)
    ext_lstm = keras.Model(lstm.input, lstm.get_layer("embedding_lstm").output)
    ext_cnn.trainable = ext_lstm.trainable = False
    e_img = keras.Input(shape=(TAM_IMG, TAM_IMG, 3), name="imagen")
    e_seq = keras.Input(shape=(TAM_VENTANA, 3), name="secuencia")
    x = layers.Concatenate()([ext_cnn(e_img), ext_lstm(e_seq)])
    x = layers.Dense(STACK_DENSA, activation="relu", name="stack_densa")(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax", name="stack_salida")(x)
    return keras.Model([e_img, e_seq], salida, name="Stacking_mini")


def crear_regresion_mini():
    entrada = keras.Input(shape=(TAM_VENTANA, 3), name="secuencia")
    x = layers.LSTM(REG_UNIDADES, name="lstm_reg")(entrada)
    x = layers.Dense(REG_DENSA, activation="relu", name="reg_densa")(x)
    x = layers.Dropout(0.2)(x)
    salida = layers.Dense(HORIZONTE * 3, name="prediccion")(x)
    return keras.Model(entrada, salida, name="Regresion_mini")


def entrenar(modelo, X, y, Xv, yv, perdida, lr=LR):
    modelo.compile(optimizer=keras.optimizers.Adam(lr), loss=perdida,
                   metrics=["accuracy"] if "entropy" in perdida else ["mae"])
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA,
                                           restore_best_weights=True)
    t0 = time.perf_counter()
    h = modelo.fit(X, y, validation_data=(Xv, yv), epochs=EPOCAS, batch_size=TAM_LOTE,
                   callbacks=[parada], verbose=0)
    print(f"  {modelo.name:<16} {modelo.count_params():>7} parámetros  "
          f"{len(h.history['loss'])} épocas  {time.perf_counter() - t0:.1f} s")


def exportar_lstm(hc, prefijo, capa):
    w, u, b = capa.get_weights()       # Keras: orden de compuertas i, f, c(g), o
    hc.arreglo(f"{prefijo}_KERNEL", w)  # (entradas, 4*unidades)
    hc.arreglo(f"{prefijo}_REC", u)     # (unidades, 4*unidades)  pesos recurrentes
    hc.arreglo(f"{prefijo}_BIAS", b)


def exportar_densa(hc, prefijo, capa):
    w, b = capa.get_weights()          # (entradas, salidas)
    hc.arreglo(f"{prefijo}_W", w)
    hc.arreglo(f"{prefijo}_B", b)


# =====================================================================
# 5. PROGRAMA PRINCIPAL
# =====================================================================
def main():
    CARPETA_SALIDA.mkdir(exist_ok=True)
    CARPETA_C.mkdir(exist_ok=True)

    # ---------- Datos, ventanas y características (igual que 01/02) ----------
    df = s01.cargar_datos(RUTA_DATOS)
    Xv, y_txt = s01.crear_ventanas(df, TAM_VENTANA, PASO)
    F = s01.tabla_caracteristicas(Xv)
    if list(F.columns) != FEATURES_C:
        raise SystemExit("Las características del script 01 no coinciden con las que "
                         "calcula el código C. Actualiza FEATURES_C y ml_inferencia.c.")
    cod = LabelEncoder()
    y = cod.fit_transform(y_txt)
    clases = [str(c) for c in cod.classes_]
    n_cl = len(clases)

    # Misma división (y misma semilla) que los scripts 01 y 02
    idx = np.arange(len(y))
    i_resto, i_te = train_test_split(idx, test_size=PORC_TEST, stratify=y, random_state=SEMILLA)
    i_tr, i_val = train_test_split(i_resto, test_size=PORC_VAL / (PORC_TRAIN + PORC_VAL),
                                   stratify=y[i_resto], random_state=SEMILLA)
    print(f"Ventanas: train={len(i_tr)} val={len(i_val)} test={len(i_te)}  clases={clases}\n")

    F_np = F.to_numpy(np.float32)
    escalador = StandardScaler().fit(F_np[i_tr])
    Fs = escalador.transform(F_np).astype(np.float32)

    filas = []

    def registrar(nombre, pred_val, pred_te, bytes_modelo):
        filas.append({"modelo": nombre,
                      "f1_val": f1_score(y[i_val], pred_val, average="macro"),
                      "accuracy_test": accuracy_score(y[i_te], pred_te),
                      "f1_test": f1_score(y[i_te], pred_te, average="macro"),
                      "flash_KB": bytes_modelo / 1024})

    # ======================= CLÁSICOS =======================
    print("Entrenando clasificadores clásicos (versión ESP32)...")
    hc = ArchivoC("Parámetros de los modelos para ESP32-S3")
    hc.comentario("Generales")
    hc.define("ML_FS", FS)
    hc.define("ML_TAM_VENTANA", TAM_VENTANA)
    hc.define("ML_N_CLASES", n_cl)
    hc.define("ML_N_FEAT", len(FEATURES_C))
    hc.lineas.append("static const char *const ML_CLASES[ML_N_CLASES] = {" +
                     ", ".join(f'"{c}"' for c in clases) + "};")
    hc.comentario("StandardScaler (común a todos los clásicos)")
    hc.arreglo("ESC_MEDIA", escalador.mean_)
    hc.arreglo("ESC_ESCALA", escalador.scale_)
    b0 = hc.bytes_total

    def tam_desde(b_inicio):
        return hc.bytes_total - b_inicio

    # --- Naive Bayes ---
    nb = GaussianNB().fit(Fs[i_tr], y[i_tr])
    hc.comentario("Naive Bayes gaussiano")
    b = hc.bytes_total
    hc.arreglo("NB_MEDIA", nb.theta_)
    hc.arreglo("NB_VAR", nb.var_)
    hc.arreglo("NB_LOG_PRIOR", np.log(nb.class_prior_))
    registrar("Naive Bayes", nb.predict(Fs[i_val]), nb.predict(Fs[i_te]), tam_desde(b))

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=RF_ARBOLES, max_depth=RF_PROFUNDIDAD,
                                random_state=SEMILLA).fit(Fs[i_tr], y[i_tr])
    hc.comentario("Random Forest: todos los árboles concatenados; RF_INICIO = nodo raíz de cada uno")
    b = hc.bytes_total
    feat, umb, izq, der, prob, inicios = [], [], [], [], [], []
    offset = 0
    for est in rf.estimators_:
        t = est.tree_
        hojas = t.children_left == -1
        inicios.append(offset)
        feat.append(np.where(hojas, -1, t.feature))
        umb.append(np.where(hojas, 0, t.threshold))
        izq.append(np.where(hojas, -1, t.children_left + offset))
        der.append(np.where(hojas, -1, t.children_right + offset))
        v = t.value[:, 0, :]
        prob.append(v / v.sum(axis=1, keepdims=True))
        offset += t.node_count
    hc.define("RF_N_ARBOLES", RF_ARBOLES)
    hc.define("RF_N_NODOS", offset)
    hc.arreglo("RF_INICIO", inicios, "int16_t")
    hc.arreglo("RF_FEATURE", np.concatenate(feat), "int16_t")
    hc.arreglo("RF_UMBRAL", np.concatenate(umb))
    hc.arreglo("RF_IZQ", np.concatenate(izq), "int16_t")
    hc.arreglo("RF_DER", np.concatenate(der), "int16_t")
    hc.arreglo("RF_PROB", np.concatenate(prob))          # (RF_N_NODOS, ML_N_CLASES)
    registrar("Random Forest", rf.predict(Fs[i_val]), rf.predict(Fs[i_te]), tam_desde(b))

    # --- SVM RBF ---
    svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=SEMILLA).fit(Fs[i_tr], y[i_tr])
    hc.comentario("SVM RBF uno-contra-uno: K(x,s)=exp(-gamma*|x-s|^2)")
    b = hc.bytes_total
    hc.define("SVM_N_SV", len(svm.support_vectors_))
    hc.define("SVM_GAMMA", f"{svm._gamma:.9g}f")
    hc.arreglo("SVM_SV", svm.support_vectors_)                 # (N_SV, N_FEAT)
    hc.arreglo("SVM_N_POR_CLASE", svm.n_support_, "int16_t")
    hc.arreglo("SVM_COEF", svm.dual_coef_)                     # (N_CLASES-1, N_SV)
    hc.arreglo("SVM_INTERCEPT", svm.intercept_)                # (N_CLASES*(N_CLASES-1)/2)
    registrar("SVM (RBF)", svm.predict(Fs[i_val]), svm.predict(Fs[i_te]), tam_desde(b))

    clasicos = {"nb": nb, "rf": rf, "svm": svm}   # [Tarea 2] solo los 3 ML del enunciado

    # ======================= REDES =======================
    print("\nEntrenando redes reducidas...")
    X_tr, X_val, X_te = Xv[i_tr], Xv[i_val], Xv[i_te]
    media = X_tr.reshape(-1, 3).mean(axis=0)
    desv = X_tr.reshape(-1, 3).std(axis=0) + 1e-8
    norm = lambda a: ((a - media) / desv).astype(np.float32)   # noqa: E731
    limites = [(float(X_tr[:, :, e].min()), float(X_tr[:, :, e].max())) for e in range(3)]
    gaf = lambda A: np.stack([s02.ventana_a_imagen(v, limites, TAM_IMG) for v in A])  # noqa: E731
    img_tr, img_val, img_te = gaf(X_tr), gaf(X_val), gaf(X_te)
    seq_tr, seq_val, seq_te = norm(X_tr), norm(X_val), norm(X_te)
    y_tr, y_val = y[i_tr], y[i_val]

    cnn = crear_cnn_mini(n_cl)
    entrenar(cnn, img_tr, y_tr, img_val, y_val, "sparse_categorical_crossentropy")
    lstm = crear_lstm_mini(n_cl)
    entrenar(lstm, seq_tr, y_tr, seq_val, y_val, "sparse_categorical_crossentropy")
    stack = crear_stacking_mini(cnn, lstm, n_cl)
    entrenar(stack, [img_tr, seq_tr], y_tr, [img_val, seq_val], y_val,
             "sparse_categorical_crossentropy")

    def pred(m, x):
        return m.predict(x, verbose=0).argmax(axis=1)

    hc.comentario("Preprocesamiento de las redes")
    hc.define("ML_TAM_IMG", TAM_IMG)
    hc.arreglo("RED_MEDIA", media)
    hc.arreglo("RED_DESV", desv)
    hc.arreglo("GAF_LIMITES", np.array(limites))         # (3 ejes, [min, max])

    hc.comentario("CNN mini (BatchNorm ya fusionado). Kernel conv: [ky][kx][c_ent][c_sal]")
    b = hc.bytes_total
    for i, f in enumerate(CNN_FILTROS):
        hc.define(f"CNN_F{i + 1}", f)
    hc.define("CNN_EMB", CNN_EMB)
    for i in range(3):
        w, bb = plegar_batchnorm(cnn.get_layer(f"conv{i}"), cnn.get_layer(f"bn{i}"))
        hc.arreglo(f"CNN_C{i + 1}_W", w)
        hc.arreglo(f"CNN_C{i + 1}_B", bb)
    exportar_densa(hc, "CNN_EMB", cnn.get_layer("embedding_cnn"))
    exportar_densa(hc, "CNN_OUT", cnn.get_layer("salida_cnn"))
    registrar("CNN mini", pred(cnn, img_val), pred(cnn, img_te), tam_desde(b))

    hc.comentario("LSTM mini (compuertas en orden i, f, g, o como en Keras)")
    b = hc.bytes_total
    hc.define("LSTM_U", LSTM_UNIDADES)
    hc.define("LSTM_EMB", LSTM_EMB)
    exportar_lstm(hc, "LSTM", lstm.get_layer("lstm"))
    exportar_densa(hc, "LSTM_EMB", lstm.get_layer("embedding_lstm"))
    exportar_densa(hc, "LSTM_OUT", lstm.get_layer("salida_lstm"))
    registrar("LSTM mini", pred(lstm, seq_val), pred(lstm, seq_te), tam_desde(b))

    hc.comentario("Stacking mini: concat(emb_cnn, emb_lstm) -> densa -> softmax")
    b = hc.bytes_total
    hc.define("STACK_DENSA", STACK_DENSA)
    exportar_densa(hc, "STACK_D1", stack.get_layer("stack_densa"))
    exportar_densa(hc, "STACK_OUT", stack.get_layer("stack_salida"))
    registrar("Stacking mini", pred(stack, [img_val, seq_val]), pred(stack, [img_te, seq_te]),
              tam_desde(b))

    # ======================= REGRESIÓN (igual que script 03, modo pronóstico) =========
    print("\nEntrenando regresión LSTM reducida...")
    senal = df[["ax", "ay", "az"]].to_numpy(np.float32)
    r_tr, r_val, r_te = s03.dividir_cronologico(senal)
    r_media, r_desv = r_tr.mean(axis=0), r_tr.std(axis=0) + 1e-8
    rn = lambda a: (a - r_media) / r_desv                    # noqa: E731
    Xr_tr, yr_tr = s03.ventanas_pronostico(rn(r_tr))
    Xr_val, yr_val = s03.ventanas_pronostico(rn(r_val))
    Xr_te, yr_te = s03.ventanas_pronostico(rn(r_te))
    reg = crear_regresion_mini()
    entrenar(reg, Xr_tr, yr_tr.reshape(len(yr_tr), -1), Xr_val,
             yr_val.reshape(len(yr_val), -1), "mse")
    p_te = reg.predict(Xr_te, verbose=0).reshape(-1, HORIZONTE, 3) * r_desv + r_media
    real_te = yr_te * r_desv + r_media
    base_te = np.repeat(Xr_te[:, -1:, :] * r_desv + r_media, HORIZONTE, axis=1)
    mae_reg = mean_absolute_error(real_te.reshape(-1, 3), p_te.reshape(-1, 3))
    mae_base = mean_absolute_error(real_te.reshape(-1, 3), base_te.reshape(-1, 3))

    hc.comentario("Regresión LSTM mini: 100 muestras pasadas -> HORIZONTE futuras (ax, ay, az)")
    b = hc.bytes_total
    hc.define("REG_U", REG_UNIDADES)
    hc.define("REG_DENSA", REG_DENSA)
    hc.define("REG_HORIZONTE", HORIZONTE)
    hc.arreglo("REG_MEDIA", r_media)
    hc.arreglo("REG_DESV", r_desv)
    exportar_lstm(hc, "REG_LSTM", reg.get_layer("lstm_reg"))
    exportar_densa(hc, "REG_D1", reg.get_layer("reg_densa"))
    exportar_densa(hc, "REG_OUT", reg.get_layer("prediccion"))
    kb_reg = tam_desde(b) / 1024
    hc.guardar(CARPETA_C / "modelos_esp32.h", "MODELOS_ESP32_H")

    # ======================= VECTORES DE PRUEBA =======================
    # Todas las ventanas de TEST con lo que respondió Python. El código C
    # debe reproducir lo mismo (clase idéntica, probabilidades ~1e-4).
    vp = ArchivoC("Vectores de prueba: ventanas de TEST y respuesta de Python")
    vp.define("VP_N", len(i_te))
    vp.arreglo("VP_VENTANAS", X_te)                             # (VP_N, 100, 3) en g
    vp.arreglo("VP_REAL", y[i_te], "uint8_t")
    for nombre, m in clasicos.items():
        vp.arreglo(f"VP_{nombre.upper()}", m.predict(Fs[i_te]), "uint8_t")
    vp.arreglo("VP_FEAT", F_np[i_te])                           # características sin escalar
    vp.arreglo("VP_PROB_CNN", cnn.predict(img_te, verbose=0))
    vp.arreglo("VP_PROB_LSTM", lstm.predict(seq_te, verbose=0))
    vp.arreglo("VP_PROB_STACK", stack.predict([img_te, seq_te], verbose=0))
    sel = np.linspace(0, len(Xr_te) - 1, 20).astype(int)        # 20 ventanas de regresión
    vp.define("VP_REG_N", len(sel))
    vp.arreglo("VP_REG_VENTANAS", Xr_te[sel] * r_desv + r_media)
    vp.arreglo("VP_REG_SALIDA", p_te[sel])
    vp.guardar(CARPETA_C / "vectores_prueba.h", "VECTORES_PRUEBA_H")

    # ======================= RESUMEN =======================
    tabla = pd.DataFrame(filas)
    tabla.to_csv(CARPETA_SALIDA / "comparacion_esp32.csv", index=False)
    print("\n=== MODELOS PARA ESP32-S3 (métricas en TEST) ===")
    print(tabla.to_string(index=False, float_format="%.3f"))
    print(f"\nRegresión LSTM mini: MAE={mae_reg:.4f} g  vs baseline persistencia="
          f"{mae_base:.4f} g   ({kb_reg:.1f} KB)")
    print(f"\nTotal de parámetros en flash: {hc.bytes_total / 1024:.1f} KB "
          f"(el ESP32-S3 tiene 4-16 MB de flash)")

    for nombre, m in [("cnn", cnn), ("lstm", lstm), ("stacking", stack), ("regresion", reg)]:
        m.save(CARPETA_SALIDA / f"modelo_{nombre}_mini.keras")
    json.dump({"clases": clases, "media": media.tolist(), "desv": desv.tolist(),
               "limites_gaf": limites, "reg_media": r_media.tolist(),
               "reg_desv": r_desv.tolist(), "TAM_VENTANA": TAM_VENTANA, "TAM_IMG": TAM_IMG,
               "HORIZONTE": HORIZONTE, "FS": FS},
              open(CARPETA_SALIDA / "preprocesamiento_esp32.json", "w"), indent=2)
    print(f"\nCódigo C generado en '{CARPETA_C.name}/': modelos_esp32.h, vectores_prueba.h")
    print("Siguiente paso: prueba en PC ->  cd ../prueba_pc && make && ./prueba_pc")


if __name__ == "__main__":
    main()
