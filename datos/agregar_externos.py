"""
agregar_externos.py - [AGREGADO Tarea 2] Suma muestras de otros grupos a las nuestras, ALINEANDO LA ORIENTACIÓN.

Por qué: el modelo depende de cómo va puesto el sensor. En nuestros datos (lumbar) la gravedad cae en +Y
(≈ -0,15 / 0,96 / -0,05 g), X es el eje lateral y Z el eje adelante-atrás. Otros grupos montaron el sensor
girado (ej. gravedad en +X). Si se mezclan sin alinear, el modelo aprende basura.

Qué hace con cada sesión externa (persona + día):
  1. Lee el CSV (detecta el formato: en g o en m/s²) y pasa todo a g.
  2. Calcula la gravedad media de esa sesión al CAMINAR.
  3. Calcula la rotación más corta que lleva esa gravedad a la nuestra (fórmula de Rodrigues)
     y la aplica a TODAS las actividades de la sesión (así se conserva la inclinación propia de correr/saltar).
  4. 200 Hz -> 50 Hz (promedio de 4), recorta 3 s por lado (igual que convertir_datos.py).
  5. «Quieto» no se usa para entrenar (es la regla de umbral), solo se informa su desviación para validar el umbral.

Uso:  python3 agregar_externos.py externos datos_propios.csv datos_todos.csv
      (carpeta con las muestras externas, nuestros datos ya convertidos, archivo de salida)
"""
import glob, os, re, sys
import numpy as np
import pandas as pd

G = 9.80665
ETIQ = {"caminar": "caminar", "walk": "caminar", "trotar": "trotar", "jog": "trotar",
        "correr": "correr", "run": "correr", "saltar": "saltar", "jump": "saltar", "quieto": "quieto"}


def leer(f):
    d = pd.read_csv(f)
    if "acc_x_ms2" in d:                                       # formato de nuestro panel
        a, suj, lab = d[["acc_x_ms2", "acc_y_ms2", "acc_z_ms2"]].to_numpy() / G, None, None
    else:
        a = d[["ax", "ay", "az"]].to_numpy(dtype=float)
        if np.linalg.norm(a, axis=1).mean() > 3:               # viene en m/s²
            a = a / G
        suj, lab = str(d["sujeto"].iloc[0]), str(d["label"].iloc[0])
    if lab is None or lab.lower() not in ETIQ:                 # etiqueta desde el nombre del archivo
        lab = next((k for k in ETIQ if re.search(k, os.path.basename(f), re.I)), None)
    m = re.search(r"(\d{8})_\d{6}", os.path.basename(f))       # fecha de la sesión
    return a, suj, ETIQ.get(str(lab).lower()), m.group(1) if m else ""


def rot_entre(u, v):
    """Rotación más corta que lleva el vector u al vector v (Rodrigues)."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    k, c = np.cross(u, v), float(np.dot(u, v))
    s = np.linalg.norm(k)
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]) / s
    return np.eye(3) + s * K + (1 - c) * K @ K


carpeta, propios, salida = (sys.argv[1:4] + ["externos", "datos_propios.csv", "datos_todos.csv"][len(sys.argv) - 1:])[:3]
nuestros = pd.read_csv(propios)
ref = nuestros[nuestros.label == "caminar"][["ax", "ay", "az"]].mean().to_numpy()
print(f"Gravedad de referencia (nuestro caminar): {np.round(ref, 3)} g")

ses = {}
for f in sorted(glob.glob(os.path.join(carpeta, "**", "*.csv"), recursive=True)):
    a, suj, lab, fecha = leer(f)
    if suj is None or lab is None:
        print("[AVISO] se omite", f); continue
    grupo = os.path.relpath(f, carpeta).split(os.sep)[0].lower()
    ses.setdefault((f"{grupo}_{suj}".lower(), fecha), []).append((os.path.basename(f), lab, a))

partes, t0 = [], int(nuestros.timestamp_ms.max()) + 20
print(f"\n{'sesión':28s} {'gravedad original (g)':>24s}  giro   {'después':>22s}")
for (suj, fecha), archivos in ses.items():
    cam = [a for _, lab, a in archivos if lab == "caminar"]
    g = np.concatenate(cam).mean(axis=0)
    R = rot_entre(g, ref)
    ang = np.degrees(np.arccos(np.clip(np.dot(g, ref) / np.linalg.norm(g) / np.linalg.norm(ref), -1, 1)))
    print(f"{suj + ' ' + fecha:28s} {str(np.round(g, 2)):>24s}  {ang:4.0f}°  {str(np.round(R @ g, 2)):>22s}")
    for nombre, lab, a in archivos:
        a = a @ R.T
        n = len(a) // 4 * 4
        a = a[:n].reshape(-1, 4, 3).mean(axis=1)[150:-150]
        if lab == "quieto":
            print(f"    quieto {nombre[:30]}: desv. |a| en ventanas de 2 s = "
                  f"{np.median([np.linalg.norm(a[i:i+100], axis=1).std() for i in range(0, len(a) - 100, 50)]):.3f} g"
                  " (umbral 0,03) -> no se usa para entrenar")
            continue
        t = t0 + np.arange(len(a)) * 20
        t0 = t[-1] + 20
        partes.append(pd.DataFrame({"timestamp_ms": t, "sujeto": suj, "ax": a[:, 0].round(4),
                                    "ay": a[:, 1].round(4), "az": a[:, 2].round(4), "label": lab}))

ext = pd.concat(partes)
todo = pd.concat([nuestros, ext])
todo.to_csv(salida, index=False)
print(f"\nGuardado {salida}: {len(nuestros)} filas nuestras + {len(ext)} externas = {len(todo)}")
print((todo.groupby(["sujeto", "label"]).size() / 50).round().astype(int).unstack().to_string())
