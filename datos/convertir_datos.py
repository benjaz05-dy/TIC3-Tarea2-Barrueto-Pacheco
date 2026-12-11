"""
convertir_datos.py - Convierte los CSV de captura (200 Hz, m/s², un archivo por persona y actividad)
al formato del código del curso: timestamp_ms, sujeto, ax, ay, az, label  (g, 50 Hz).

  * 200 Hz -> 50 Hz: promedio de 4 muestras consecutivas (filtro anti-alias simple)
  * m/s² -> g: dividir por 9.80665
  * se descartan 3 s al inicio y al final de cada sesión (transiciones al empezar/terminar)
  * la etiqueta y el sujeto salen del nombre del archivo

Nombres de archivo: <sujeto>_<actividad>[_<lo que sea>].csv  con actividad = walk | jog | run | jump
(ej. barruet_walk.csv, barruet_walk_2.csv para una segunda sesión). Los CSV son los que exporta el panel.
Si el CSV viene del panel con las columnas sujeto/label (etiquetado en la GUI), se usan esas columnas y el nombre da igual.

Uso: python3 convertir_datos.py carpeta_con_csv_crudos [salida.csv]   (por defecto -> datos_propios.csv)
"""
import glob, os, sys
import numpy as np
import pandas as pd

G = 9.80665
ACT = {"walk": "caminar", "jog": "trotar", "run": "correr", "jump": "saltar"}
carpeta = sys.argv[1] if len(sys.argv) > 1 else "crudos"
partes, t0 = [], 0
for f in sorted(glob.glob(os.path.join(carpeta, "*_*.csv"))):
    trozos = os.path.splitext(os.path.basename(f))[0].split("_")
    sujeto, act = trozos[0], trozos[1]
    d = pd.read_csv(f)
    if act not in ACT and "label" in d and str(d["label"].iloc[0]) in ACT.values():
        # CSV exportado desde el panel con etiqueta (RF2): sujeto y actividad salen de sus columnas
        sujeto, act = str(d["sujeto"].iloc[0]), {v: k for k, v in ACT.items()}[str(d["label"].iloc[0])]
    if act not in ACT:
        print(f"[AVISO] {os.path.basename(f)}: actividad '{act}' desconocida (usar walk/jog/run/jump), se omite"); continue
    a = d[["acc_x_ms2", "acc_y_ms2", "acc_z_ms2"]].to_numpy() / G
    n = len(a) // 4 * 4
    a = a[:n].reshape(-1, 4, 3).mean(axis=1)          # 50 Hz
    a = a[150:len(a) - 150]                           # recorta 3 s por lado
    t = t0 + np.arange(len(a)) * 20
    t0 = t[-1] + 20
    partes.append(pd.DataFrame({"timestamp_ms": t, "sujeto": sujeto, "ax": a[:, 0].round(4),
                                "ay": a[:, 1].round(4), "az": a[:, 2].round(4), "label": ACT[act]}))
    print(f"{os.path.basename(f):22s} {sujeto:8s} {ACT[act]:8s} {len(a)} muestras ({len(a)/50:.0f} s)")
out = pd.concat(partes)
salida = sys.argv[2] if len(sys.argv) > 2 else "datos_propios.csv"
out.to_csv(salida, index=False)
print(f"Guardado {salida}:", len(out), "filas")
