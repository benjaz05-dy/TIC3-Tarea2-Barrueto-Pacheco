"""
=====================================================================
 04 - INFERENCIA EN TIEMPO REAL CON LOS MODELOS ENTRENADOS (Raspberry Pi)
=====================================================================
Usa los modelos que dejaron los scripts 01, 02 y 03 para predecir
con datos NUEVOS de un acelerómetro triaxial (ax, ay, az en [g]).

¿QUÉ HACE?
  1. Lee muestras del acelerómetro a FS Hz (50 Hz por defecto).
  2. Las guarda en un BUFFER circular de TAM_VENTANA muestras (100 = 2 s).
  3. Cada PASO muestras nuevas (50 = cada 1 s) toma la ventana y la pasa por:
        - Clasificadores clásicos (.joblib)  -> características -> clase
        - CNN      (.tflite / .keras)        -> imagen GAF     -> clase
        - LSTM     (.tflite / .keras)        -> secuencia      -> clase
        - Stacking (.tflite / .keras)        -> imagen + secuencia -> clase
        - Regresión LSTM                     -> próximas HORIZONTE muestras
  4. Muestra los resultados en pantalla y los guarda en un CSV.
  5. Si la fuente trae etiqueta real (CSV), calcula la accuracy en vivo;
     para la regresión compara el pronóstico con lo que realmente llegó.

FUENTES DE DATOS (--fuente)
  mpu6050   Sensor real MPU-6050 / MPU-9250 por I2C (pines SDA=GPIO2, SCL=GPIO3)
  adxl345   Sensor real ADXL345 por I2C
  csv       Reproduce un archivo CSV/JSON (ax, ay, az [, label]) como si fuera
            el sensor. Con --tiempo-real respeta los 50 Hz; si no, va rápido.
  simulado  Genera señales sintéticas de quieto/caminar/correr/saltar.

CÓMO EJECUTAR (primero entrenar: cd ../../entrenamiento/raspberry && ./entrenar.sh)
  python3 04_inferencia_raspberry.py --fuente csv     # usa ../../datos/datos_acelerometro.csv
  python3 04_inferencia_raspberry.py --fuente simulado --segundos 30
  python3 04_inferencia_raspberry.py --fuente mpu6050
  python3 04_inferencia_raspberry.py --fuente mpu6050 --modelos clasico,cnn

DEPENDENCIAS
  pip install numpy pandas scikit-learn joblib
  + para redes: tensorflow  (o el intérprete liviano: pip install ai-edge-litert
                             / tflite-runtime)
  + para sensor real: pip install smbus2   (y activar I2C con raspi-config)
=====================================================================
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # silencia mensajes de TensorFlow
import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter, deque
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================
# 1. CONFIGURACIÓN POR DEFECTO (se pueden cambiar por línea de comandos)
# =====================================================================
# Los modelos se buscan donde los dejaron los scripts 01, 02 y 03:
#   entrenamiento/raspberry/salidas_clasicos, salidas_deep, salidas_regresion
DIRECTORIO_SCRIPT = Path(__file__).resolve().parent
CARPETA_ENTRENAMIENTO = DIRECTORIO_SCRIPT.parent.parent / "entrenamiento" / "raspberry"
CARPETA_DATOS = DIRECTORIO_SCRIPT.parent.parent / "datos"
CARPETA_CLASICOS = CARPETA_ENTRENAMIENTO / "salidas_clasicos"
CARPETA_DEEP = CARPETA_ENTRENAMIENTO / "salidas_deep"
CARPETA_REGRESION = CARPETA_ENTRENAMIENTO / "salidas_regresion"

FS = 50             # Debe ser la MISMA frecuencia usada al entrenar
TAM_VENTANA = 100   # Se sobrescribe con lo que diga preprocesamiento.json
PASO = 50           # Cada cuántas muestras nuevas se hace una predicción

warnings.filterwarnings("ignore")


# =====================================================================
# 2. PREPROCESAMIENTO (debe ser IDÉNTICO al del entrenamiento)
# =====================================================================
# Se intenta importar las funciones directamente desde los scripts de
# entrenamiento: así, si un alumno modificó extraer_caracteristicas() o el
# GAF, la inferencia usa SU versión. Si no se puede (por ejemplo, porque
# en la Raspberry no está instalado TensorFlow completo), se usa una copia.
def _importar_desde(nombre_archivo, funcion):
    ruta = CARPETA_ENTRENAMIENTO / nombre_archivo
    if not ruta.exists():
        return None
    try:
        argv_original = sys.argv
        sys.argv = [str(ruta)]                      # evita que lea nuestros argumentos
        spec = importlib.util.spec_from_file_location(ruta.stem.replace("-", "_"), ruta)
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)
        return getattr(modulo, funcion)
    except Exception:                               # noqa: BLE001
        return None
    finally:
        sys.argv = argv_original


def _extraer_caracteristicas_local(ventana, fs=FS):
    """Copia de extraer_caracteristicas() del script 01."""
    magnitud = np.linalg.norm(ventana, axis=1)
    canales = {"x": ventana[:, 0], "y": ventana[:, 1], "z": ventana[:, 2], "mag": magnitud}
    c = {}
    for nombre, s in canales.items():
        c[f"{nombre}_media"] = s.mean()
        c[f"{nombre}_std"] = s.std()
        c[f"{nombre}_min"] = s.min()
        c[f"{nombre}_max"] = s.max()
        c[f"{nombre}_rango"] = s.max() - s.min()
        c[f"{nombre}_rms"] = np.sqrt(np.mean(s ** 2))
        espectro = np.abs(np.fft.rfft(s - s.mean()))
        frecuencias = np.fft.rfftfreq(len(s), d=1 / fs)
        c[f"{nombre}_frec_dom"] = frecuencias[espectro.argmax()]
        c[f"{nombre}_energia"] = np.sum(espectro ** 2) / len(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(ventana.T))
    c["corr_xy"], c["corr_xz"], c["corr_yz"] = corr[0, 1], corr[0, 2], corr[1, 2]
    return c


def _ventana_a_imagen_local(ventana, limites, tam_img=32):
    """Copia de ventana_a_imagen() del script 02 (Gramian Angular Field)."""
    canales = []
    for eje in range(3):
        s = np.array([t.mean() for t in np.array_split(ventana[:, eje], tam_img)])
        mn, mx = limites[eje]
        s = np.clip((s - mn) / (mx - mn + 1e-8), 0, 1)
        phi = np.arccos(s)
        canales.append(np.cos(phi[:, None] + phi[None, :]))
    return np.stack(canales, axis=-1).astype(np.float32)


extraer_caracteristicas = (_importar_desde("01_clasificadores_clasicos.py",
                                           "extraer_caracteristicas")
                           or _extraer_caracteristicas_local)
ventana_a_imagen = None   # se resuelve al cargar el modelo CNN (necesita TAM_IMG)


# =====================================================================
# 3. FUENTES DE DATOS (el "sensor")
# =====================================================================
class SensorMPU6050:
    """
    MPU-6050 por I2C. Conexión típica en Raspberry Pi:
        VCC -> 3.3 V (pin 1)   GND -> GND (pin 6)
        SDA -> GPIO2 (pin 3)   SCL -> GPIO3 (pin 5)
    Rango ±2 g  ->  1 g = 16384 cuentas.
    OJO: la ORIENTACIÓN del sensor debe ser la misma que al grabar los datos
    de entrenamiento (en los datos, quieto => ay ≈ -1 g).
    """
    DIRECCION = 0x68
    PWR_MGMT_1, ACCEL_CONFIG, ACCEL_XOUT_H = 0x6B, 0x1C, 0x3B

    def __init__(self, bus=1, direccion=DIRECCION):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.dir = direccion
        self.bus.write_byte_data(self.dir, self.PWR_MGMT_1, 0x00)    # despertar
        self.bus.write_byte_data(self.dir, self.ACCEL_CONFIG, 0x00)  # ±2 g
        time.sleep(0.1)

    def leer(self):
        d = self.bus.read_i2c_block_data(self.dir, self.ACCEL_XOUT_H, 6)
        crudo = [int.from_bytes(bytes(d[i:i + 2]), "big", signed=True) for i in (0, 2, 4)]
        return [v / 16384.0 for v in crudo], None   # (ax, ay, az), sin etiqueta


class SensorADXL345:
    """ADXL345 por I2C (dirección 0x53), resolución completa ±2 g (≈ 3.9 mg/LSB)."""
    DIRECCION = 0x53

    def __init__(self, bus=1, direccion=DIRECCION):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.dir = direccion
        self.bus.write_byte_data(self.dir, 0x2C, 0x09)   # BW_RATE: 50 Hz
        self.bus.write_byte_data(self.dir, 0x31, 0x08)   # FULL_RES, ±2 g
        self.bus.write_byte_data(self.dir, 0x2D, 0x08)   # POWER_CTL: medir

    def leer(self):
        d = self.bus.read_i2c_block_data(self.dir, 0x32, 6)
        crudo = [int.from_bytes(bytes(d[i:i + 2]), "little", signed=True) for i in (0, 2, 4)]
        return [v * 0.0039 for v in crudo], None


class FuenteArchivo:
    """Reproduce un CSV/JSON como si llegaran muestras del sensor."""

    def __init__(self, ruta):
        ruta = Path(ruta)
        if ruta.suffix.lower() == ".json":
            with open(ruta, encoding="utf-8") as f:
                contenido = json.load(f)
            if isinstance(contenido, dict):
                lista = next((v for v in contenido.values()
                              if isinstance(v, list) and v and isinstance(v[0], dict)), None)
                contenido = lista if lista is not None else contenido
            df = pd.DataFrame(contenido)
        else:
            df = pd.read_csv(ruta)
        cols = {c.lower().strip(): c for c in df.columns}
        buscar = lambda opciones: next((cols[o] for o in opciones if o in cols), None)  # noqa: E731
        ejes = [buscar(["ax", "acc_x", "accel_x", "x"]), buscar(["ay", "acc_y", "accel_y", "y"]),
                buscar(["az", "acc_z", "accel_z", "z"])]
        if None in ejes:
            raise ValueError(f"El archivo debe tener columnas ax, ay, az. Tiene: {list(df.columns)}")
        col_label = buscar(["label", "etiqueta", "clase", "class", "actividad", "activity"])
        self.datos = df[ejes].to_numpy(np.float32)
        self.etiquetas = df[col_label].astype(str).to_numpy() if col_label else None
        self.i = 0
        print(f"Fuente: archivo '{ruta}' ({len(self.datos)} muestras"
              f"{', con etiquetas' if col_label else ''})")

    def leer(self):
        if self.i >= len(self.datos):
            raise StopIteration
        muestra = self.datos[self.i].tolist()
        etiqueta = self.etiquetas[self.i] if self.etiquetas is not None else None
        self.i += 1
        return muestra, etiqueta


class FuenteSimulada:
    """Genera una actividad al azar cada 6-12 s (mismo modelo que los datos sintéticos)."""
    ACTIVIDADES = {"quieto": (0.0, 0.02), "caminar": (2.0, 0.4),
                   "correr": (3.0, 1.2), "saltar": (1.2, 2.0)}

    def __init__(self, fs=FS, semilla=None):
        self.fs = fs
        self.rng = np.random.default_rng(semilla)
        self._nueva_actividad()

    def _nueva_actividad(self):
        self.actividad = self.rng.choice(list(self.ACTIVIDADES))
        self.restantes = int(self.rng.integers(6 * self.fs, 12 * self.fs))
        self.fase = self.rng.uniform(0, 2 * np.pi, 3)
        self.n = 0

    def leer(self):
        if self.restantes <= 0:
            self._nueva_actividad()
        f, amp = self.ACTIVIDADES[self.actividad]
        t = self.n / self.fs
        ax = amp * np.sin(2 * np.pi * f * t + self.fase[0])
        ay = -1 + amp * 0.7 * np.sin(2 * np.pi * f * t + self.fase[1])
        az = amp * 0.5 * np.sin(2 * np.pi * 2 * f * t + self.fase[2])
        ruido = self.rng.normal(0, 0.05, 3)
        self.n += 1
        self.restantes -= 1
        return [float(ax + ruido[0]), float(ay + ruido[1]), float(az + ruido[2])], str(self.actividad)


# =====================================================================
# 4. CARGA DE MODELOS
# =====================================================================
def _crear_interprete_tflite(ruta):
    """Busca un intérprete TFLite disponible (del más liviano al más pesado)."""
    for modulo in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            mod = __import__(modulo, fromlist=["Interpreter"])
            return mod.Interpreter(model_path=str(ruta))
        except Exception:                           # noqa: BLE001
            continue
    import tensorflow as tf                         # incluye operaciones "Flex" para LSTM
    return tf.lite.Interpreter(model_path=str(ruta))


class RedNeuronal:
    """
    Envuelve un modelo .tflite (preferido, más rápido) o .keras.
    predecir({"imagen": arr, "secuencia": arr}) -> vector de salida
    Las entradas se asocian por NOMBRE, por eso funciona también con el stacking.
    """

    def __init__(self, ruta_base, preferir_tflite=True):
        self.nombre = ruta_base.stem
        self.backend = None
        tfl, ker = ruta_base.with_suffix(".tflite"), ruta_base.with_suffix(".keras")
        candidatos = [tfl, ker] if preferir_tflite else [ker, tfl]
        errores = []
        for ruta in candidatos:
            if not ruta.exists():
                continue
            try:
                if ruta.suffix == ".tflite":
                    self.interp = _crear_interprete_tflite(ruta)
                    self.interp.allocate_tensors()
                    self.entradas = self.interp.get_input_details()
                    self.salida = self.interp.get_output_details()[0]
                    self.backend = "tflite"
                else:
                    import tensorflow as tf
                    from tensorflow import keras
                    self.modelo = keras.models.load_model(ruta, compile=False)
                    # tf.function "compila" el modelo en un grafo: la primera llamada
                    # tarda, las siguientes son ~100 veces más rápidas que en modo eager.
                    self._fn = tf.function(lambda x: self.modelo(x, training=False),
                                           reduce_retracing=True)
                    self.backend = "keras"
                self.ruta = ruta
                break
            except Exception as e:                  # noqa: BLE001
                errores.append(f"{ruta.name}: {str(e)[:80]}")
                if ruta.suffix == ".tflite":
                    print(f"  [INFO] {ruta.name} necesita operaciones 'Flex' (típico en LSTM) "
                          f"que este intérprete no trae -> se usa el .keras")
        if self.backend is None:
            raise RuntimeError(f"No se pudo cargar {ruta_base.name}: {errores or 'no existe'}")

    def _nombre_entrada(self, detalle):
        n = detalle["name"].lower()
        if "imagen" in n:
            return "imagen"
        if "secuencia" in n:
            return "secuencia"
        # Respaldo: identificar por la forma (4D = imagen, 3D = secuencia)
        return "imagen" if len(detalle["shape"]) == 4 else "secuencia"

    def predecir(self, entradas):
        if self.backend == "keras":
            nombres = [t.name.split(":")[0] for t in self.modelo.inputs]
            if len(nombres) == 1:
                x = next(iter(entradas.values()))[None]
            else:
                x = [entradas["imagen" if "imagen" in n else "secuencia"][None] for n in nombres]
            return self._fn(x).numpy()[0]
        for det in self.entradas:
            dato = entradas[self._nombre_entrada(det)][None].astype(det["dtype"])
            self.interp.set_tensor(det["index"], dato)
        self.interp.invoke()
        return self.interp.get_tensor(self.salida["index"])[0]


def cargar_modelos(seleccion, preferir_tflite=True):
    global ventana_a_imagen, TAM_VENTANA
    modelos = {}

    # --- Clásicos (script 01) ---
    if "clasico" in seleccion and CARPETA_CLASICOS.exists():
        import joblib
        for ruta in sorted(CARPETA_CLASICOS.glob("modelo_*.joblib")):
            corto = {"naive": "NB", "random": "RF", "arbol": "ARBOL", "svm": "SVM",
                     "knn": "KNN"}.get(ruta.stem.replace("modelo_", ""), ruta.stem.upper())
            pipe = joblib.load(ruta)
            final = pipe.steps[-1][1] if hasattr(pipe, "steps") else pipe
            if hasattr(final, "n_jobs"):
                final.n_jobs = 1          # paralelizar UNA ventana es más lento que no hacerlo
            modelos[corto] = ("clasico", pipe)
        print(f"Clásicos cargados: {[k for k in modelos]}")

    # --- Redes (script 02) ---
    json_deep = CARPETA_DEEP / "preprocesamiento.json"
    if json_deep.exists() and {"cnn", "lstm", "stacking"} & set(seleccion):
        pre = json.loads(json_deep.read_text(encoding="utf-8"))
        TAM_VENTANA = pre["TAM_VENTANA"]
        importada = _importar_desde("02_clasificadores_deep.py", "ventana_a_imagen")
        tam_img = pre["TAM_IMG"]
        if importada is not None:
            ventana_a_imagen = lambda v, lim: importada(v, lim, tam_img)          # noqa: E731
        else:
            ventana_a_imagen = lambda v, lim: _ventana_a_imagen_local(v, lim, tam_img)  # noqa: E731
        for nombre in ("cnn", "lstm", "stacking"):
            if nombre not in seleccion:
                continue
            try:
                red = RedNeuronal(CARPETA_DEEP / f"modelo_{nombre}", preferir_tflite)
                modelos[nombre.upper()] = ("deep", red, pre)
                print(f"Red {nombre.upper()} cargada ({red.ruta.name}, backend={red.backend})")
            except Exception as e:                  # noqa: BLE001
                print(f"[AVISO] {e}")

    # --- Regresión (script 03) ---
    json_reg = CARPETA_REGRESION / "preprocesamiento.json"
    if "regresion" in seleccion and json_reg.exists():
        pre = json.loads(json_reg.read_text(encoding="utf-8"))
        try:
            red = RedNeuronal(CARPETA_REGRESION / "modelo_lstm_regresion", preferir_tflite)
            modelos["REGRESION"] = ("regresion", red, pre)
            print(f"Regresión LSTM cargada ({red.ruta.name}, modo={pre['MODO']})")
        except Exception as e:                      # noqa: BLE001
            print(f"[AVISO] {e}")

    if not modelos:
        raise SystemExit(f"No se encontró ningún modelo en '{CARPETA_ENTRENAMIENTO}'.\n"
                         "Entrena primero:  cd ../../entrenamiento/raspberry && ./entrenar.sh")
    return modelos


# =====================================================================
# 5. INFERENCIA SOBRE UNA VENTANA
# =====================================================================
def inferir(modelos, ventana):
    """
    ventana: arreglo (TAM_VENTANA, 3) en [g].
    Devuelve {nombre_modelo: (clase, confianza, ms)} y el pronóstico de regresión.
    """
    resultados, pronostico = {}, None
    features = None
    for nombre, info in modelos.items():
        t0 = time.perf_counter()
        if info[0] == "clasico":
            if features is None:
                features = pd.DataFrame([extraer_caracteristicas(ventana)])
            modelo = info[1]
            clase = str(modelo.predict(features)[0])
            conf = (float(modelo.predict_proba(features).max())
                    if hasattr(modelo, "predict_proba") and
                    getattr(modelo.named_steps.get("modelo", modelo), "probability", True)
                    else float("nan"))
            resultados[nombre] = (clase, conf, (time.perf_counter() - t0) * 1000)

        elif info[0] == "deep":
            red, pre = info[1], info[2]
            v = ventana[-pre["TAM_VENTANA"]:]
            entradas = {}
            if nombre in ("CNN", "STACKING"):
                entradas["imagen"] = ventana_a_imagen(v, pre["limites_gaf"])
            if nombre in ("LSTM", "STACKING"):
                entradas["secuencia"] = ((v - np.array(pre["media"])) /
                                         np.array(pre["desv"])).astype(np.float32)
            prob = red.predecir(entradas)
            resultados[nombre] = (pre["clases"][int(prob.argmax())], float(prob.max()),
                                  (time.perf_counter() - t0) * 1000)

        elif info[0] == "regresion":
            red, pre = info[1], info[2]
            media, desv = np.array(pre["media"]), np.array(pre["desv"])
            v = ((ventana[-pre["TAM_VENTANA"]:] - media) / desv).astype(np.float32)
            salida = red.predecir({"secuencia": v})
            if pre["MODO"] == "pronostico":
                pronostico = salida.reshape(pre["HORIZONTE"], 3) * desv + media
            else:
                pronostico = float(salida[0] * pre["obj_desv"] + pre["obj_media"])
            resultados[nombre] = (None, None, (time.perf_counter() - t0) * 1000)
    return resultados, pronostico


# =====================================================================
# 6. BUCLE PRINCIPAL
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description="Inferencia en tiempo real con acelerómetro")
    ap.add_argument("--fuente", choices=["mpu6050", "adxl345", "csv", "simulado"],
                    default="simulado")
    ap.add_argument("--archivo", default=str(CARPETA_DATOS / "datos_acelerometro.csv"),
                    help="para --fuente csv")
    ap.add_argument("--tiempo-real", action="store_true",
                    help="con csv/simulado, esperar 1/FS s entre muestras")
    ap.add_argument("--segundos", type=float, default=None, help="duración máxima")
    ap.add_argument("--paso", type=int, default=PASO, help="muestras entre predicciones")
    ap.add_argument("--modelos", default="clasico,cnn,lstm,stacking,regresion",
                    help="lista separada por comas")
    ap.add_argument("--preferir-keras", action="store_true",
                    help="usar .keras en vez de .tflite")
    ap.add_argument("--salida", default=str(DIRECTORIO_SCRIPT / "resultados_inferencia.csv"))
    ap.add_argument("--silencioso", action="store_true", help="no imprimir cada ventana")
    args = ap.parse_args()

    modelos = cargar_modelos(args.modelos.split(","), not args.preferir_keras)
    tam = max([TAM_VENTANA] + [info[2]["TAM_VENTANA"] for info in modelos.values()
                               if len(info) > 2])

    if args.fuente == "mpu6050":
        fuente = SensorMPU6050()
    elif args.fuente == "adxl345":
        fuente = SensorADXL345()
    elif args.fuente == "csv":
        fuente = FuenteArchivo(args.archivo)
    else:
        fuente = FuenteSimulada()
    es_sensor = args.fuente in ("mpu6050", "adxl345")
    esperar = es_sensor or args.tiempo_real
    max_muestras = int(args.segundos * FS) if args.segundos else None

    buffer = deque(maxlen=tam)            # últimas 'tam' muestras (buffer circular)
    buffer_lbl = deque(maxlen=tam)
    pronosticos_pendientes = []           # (índice donde empieza el futuro, pronóstico)
    errores_reg, errores_base = [], []
    aciertos, total_eval = Counter(), 0
    tiempos = {n: [] for n in modelos}
    historial = deque(maxlen=4 * tam)     # muestras recientes, para evaluar pronósticos
    n_muestra = 0
    periodo = 1.0 / FS
    t_siguiente = time.perf_counter()

    archivo_csv = open(args.salida, "w", newline="", encoding="utf-8")
    escritor = csv.writer(archivo_csv)
    nombres_clasif = [n for n, i in modelos.items() if i[0] != "regresion"]
    escritor.writerow(["muestra", "tiempo_s", "real"] + nombres_clasif +
                      [f"conf_{n}" for n in nombres_clasif])

    print(f"\nVentana = {tam} muestras ({tam / FS:.1f} s), predicción cada {args.paso} "
          f"muestras. Ctrl+C para detener.\n")
    try:
        while max_muestras is None or n_muestra < max_muestras:
            if esperar:                                     # muestreo a FS Hz
                t_siguiente += periodo
                pausa = t_siguiente - time.perf_counter()
                if pausa > 0:
                    time.sleep(pausa)
            try:
                muestra, etiqueta = fuente.leer()
            except StopIteration:
                break
            buffer.append(muestra)
            buffer_lbl.append(etiqueta)
            historial.append(muestra)
            n_muestra += 1

            # --- Evaluar pronósticos de regresión cuyo futuro ya llegó ---
            # 'ini' es el número GLOBAL de la primera muestra pronosticada.
            # La muestra global g está en historial[g - n_muestra - 1] (índice negativo).
            pendientes = []
            for ini, pron in pronosticos_pendientes:
                if n_muestra >= ini + len(pron):
                    h = list(historial)
                    real = np.array(h[len(h) - (n_muestra - ini):][:len(pron)])
                    ultimo = np.array(h[len(h) - (n_muestra - ini) - 1])
                    errores_reg.append(np.abs(real - pron).mean())
                    errores_base.append(np.abs(real - ultimo).mean())   # persistencia
                else:
                    pendientes.append((ini, pron))
            pronosticos_pendientes = pendientes

            if len(buffer) < tam or (n_muestra - tam) % args.paso != 0:
                continue

            # --- Inferencia sobre la ventana actual ---
            ventana = np.array(buffer, dtype=np.float32)
            res, pron = inferir(modelos, ventana)
            for n, (_, _, ms) in res.items():
                tiempos[n].append(ms)

            real = None
            if etiqueta is not None:
                cuenta = Counter(buffer_lbl).most_common(1)[0]
                if cuenta[1] / tam >= 0.8:                  # misma pureza que al entrenar
                    real = cuenta[0]
                    total_eval += 1
                    for n in nombres_clasif:
                        aciertos[n] += res[n][0] == real
            if isinstance(pron, np.ndarray):
                pronosticos_pendientes.append((n_muestra, pron))   # futuro = muestras n+1...

            escritor.writerow([n_muestra, f"{n_muestra / FS:.2f}", real or ""] +
                              [res[n][0] for n in nombres_clasif] +
                              [f"{res[n][1]:.3f}" for n in nombres_clasif])

            if not args.silencioso:
                votos = Counter(res[n][0] for n in nombres_clasif)
                linea = f"[{n_muestra / FS:7.2f} s]"
                if real:
                    linea += f" real={real:<8}"
                linea += " | " + "  ".join(f"{n}={res[n][0]}" for n in nombres_clasif)
                if votos:
                    linea += f" || VOTO: {votos.most_common(1)[0][0].upper()}"
                print(linea)
                if isinstance(pron, np.ndarray):
                    print(f"            pronóstico próx. {len(pron)} muestras -> "
                          f"ax={pron[:, 0].mean():+.2f} ay={pron[:, 1].mean():+.2f} "
                          f"az={pron[:, 2].mean():+.2f} g (promedio)")
                elif pron is not None:
                    print(f"            regresión -> {pron:.3f}")
    except KeyboardInterrupt:
        print("\nDetenido por el usuario.")
    finally:
        archivo_csv.close()

    # --- Resumen ---
    print("\n" + "=" * 60 + "\nRESUMEN\n" + "=" * 60)
    print(f"Muestras procesadas: {n_muestra}   ({n_muestra / FS:.1f} s de señal)")
    print(f"{'modelo':<14}{'ms/ventana':>12}" + (f"{'accuracy':>12}" if total_eval else ""))
    for n in modelos:
        t = np.mean(tiempos[n]) if tiempos[n] else float("nan")
        acc = (f"{aciertos[n] / total_eval:12.3f}" if total_eval and n in nombres_clasif
               else "")
        print(f"{n:<14}{t:12.2f}{acc}")
    if total_eval:
        print(f"(accuracy sobre {total_eval} ventanas con etiqueta real)")
    if errores_reg:
        print(f"\nRegresión: MAE pronóstico = {np.mean(errores_reg):.4f} g   "
              f"vs. baseline persistencia = {np.mean(errores_base):.4f} g "
              f"({len(errores_reg)} pronósticos)")
    print(f"\nResultados por ventana guardados en '{args.salida}'")


if __name__ == "__main__":
    main()
