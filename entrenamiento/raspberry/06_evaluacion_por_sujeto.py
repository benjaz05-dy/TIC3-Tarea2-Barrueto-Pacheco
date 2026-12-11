"""
06_evaluacion_por_sujeto.py - Evaluación SIN FUGA que pide el enunciado (RF6) usando los
MISMOS modelos, características y preprocesamiento de los scripts 01 y 02 del curso.

Los scripts 01/02 reparten ventanas traslapadas al azar entre train/val/test (el propio README del curso
advierte que eso da un resultado optimista). Este script agrega dos evaluaciones correctas:

  1) AL AZAR POR BLOQUES: cada sesión (sujeto + actividad) se corta en bloques de 10 s; los bloques
     (no las ventanas) se sortean 70/15/15 a train/val/test y las ventanas no cruzan bloques.
  2) POR SUJETO (leave-one-subject-out): se prueba con una persona y se entrena con TODAS las demás
     (nuestras 2 + las 4 de otros grupos, ya alineadas por datos/agregar_externos.py).
     La validación (early stopping de las redes) sale SOLO de la persona de entrenamiento.

Normalización, límites del GAF y StandardScaler se ajustan solo con train en cada partición.
Modelos evaluados: solo los 6 del enunciado (SVM, Naive Bayes, Random Forest, CNN-GAF, LSTM, Stacking CNN+LSTM).

Uso:  python3 06_evaluacion_por_sujeto.py ../../datos/datos_todos.csv
Salida: salidas_evaluacion/metricas_sin_fuga.csv, tabla_resumen.csv, matrices de confusión .png
"""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
RUTA = sys.argv[1] if len(sys.argv) > 1 else "../../datos/datos_propios.csv"
sys.argv = [sys.argv[0], RUTA]                        # 01/02 leen sys.argv[1] al importarse
m01 = importlib.import_module("01_clasificadores_clasicos")
m02 = importlib.import_module("02_clasificadores_deep")
from tensorflow import keras  # noqa: E402

SALIDA = Path("salidas_evaluacion"); SALIDA.mkdir(exist_ok=True)
SEG_BLOQUE = 10
SEMILLA = 42
keras.utils.set_random_seed(SEMILLA)


def silencioso(f, *a, **k):
    """Ejecuta f sin imprimir el resumen/entrenamiento de Keras."""
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def sesiones(df):
    """Separa el CSV en sesiones contiguas de (sujeto, label)."""
    clave = (df["sujeto"].astype(str) + "|" + df["label"].astype(str))
    corte = (clave != clave.shift()).cumsum()
    return [g.reset_index(drop=True) for _, g in df.groupby(corte, sort=False)]


def ventanas_df(df):
    X, y = m01.crear_ventanas(df, m01.TAM_VENTANA, m01.PASO)
    return X, y


def preparar():
    df = pd.read_csv(RUTA)   # se lee directo para conservar la columna "sujeto"
    filas = []                              # (X, y, sujeto, sesion, bloque)
    L = SEG_BLOQUE * m01.FS
    for i, s in enumerate(sesiones(df)):
        for b, ini in enumerate(range(0, len(s) - L + 1, L)):
            X, y = ventanas_df(s.iloc[ini:ini + L])
            filas.append((X, y, s["sujeto"].iloc[0], i, b))
    return filas


def juntar(filas):
    return np.concatenate([f[0] for f in filas]), np.concatenate([f[1] for f in filas])


def metricas(y, yp):
    p, r, f, _ = precision_recall_fscore_support(y, yp, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, yp), "precision": p, "recall": r, "f1": f}


def evaluar_ml(Xtr, ytr, Xte, yte):
    Ftr, Fte = m01.tabla_caracteristicas(Xtr), m01.tabla_caracteristicas(Xte)
    out = {}
    for nombre, modelo in m01.MODELOS.items():
        pipe = Pipeline([("escalador", StandardScaler()), ("modelo", clone(modelo))]).fit(Ftr, ytr)
        out[nombre] = pipe.predict(Fte)
    return out


def evaluar_dl(Xtr, ytr, Xval, yval, Xte, cod):
    ytr_n, yval_n = cod.transform(ytr), cod.transform(yval)
    media = Xtr.reshape(-1, 3).mean(0); desv = Xtr.reshape(-1, 3).std(0) + 1e-8
    norm = lambda a: ((a - media) / desv).astype(np.float32)  # noqa: E731
    lim = [(Xtr[:, :, e].min(), Xtr[:, :, e].max()) for e in range(3)]
    img = lambda a: m02.ventanas_a_imagenes(a, lim)            # noqa: E731
    itr, ival, ite = img(Xtr), img(Xval), img(Xte)
    str_, sval, ste = norm(Xtr), norm(Xval), norm(Xte)
    n = len(cod.classes_)
    keras.utils.set_random_seed(SEMILLA)
    cnn = m02.crear_cnn(n); silencioso(m02.entrenar, cnn, itr, ytr_n, ival, yval_n)
    lstm = m02.crear_lstm(n); silencioso(m02.entrenar, lstm, str_, ytr_n, sval, yval_n)
    st = m02.crear_stacking(cnn, lstm, n, ajuste_fino=m02.AJUSTE_FINO_STACKING)
    silencioso(m02.entrenar, st, [itr, str_], ytr_n, [ival, sval], yval_n)
    dec = lambda p: cod.inverse_transform(p.argmax(1))         # noqa: E731
    return {"CNN (GAF)": dec(cnn.predict(ite, verbose=0)),
            "LSTM": dec(lstm.predict(ste, verbose=0)),
            "Stacking CNN+LSTM": dec(st.predict([ite, ste], verbose=0))}


def main():
    filas = preparar()
    _, ytodo = juntar(filas)
    cod = LabelEncoder().fit(ytodo); clases = list(cod.classes_)
    rng = np.random.default_rng(SEMILLA)
    res, cms = [], {}

    # ---------------- 1) al azar por bloques (70/15/15 de los bloques de cada sesión)
    asign = {}
    for ses in sorted({f[3] for f in filas}):
        bl = [f[4] for f in filas if f[3] == ses]; rng.shuffle(bl)
        n = len(bl); nte = max(1, round(.15 * n)); nva = max(1, round(.15 * n))
        for k, b in enumerate(bl):
            asign[(ses, b)] = "test" if k < nte else ("val" if k < nte + nva else "train")
    parte = lambda p: [f for f in filas if asign[(f[3], f[4])] == p]   # noqa: E731
    Xtr, ytr = juntar(parte("train")); Xva, yva = juntar(parte("val")); Xte, yte = juntar(parte("test"))
    print(f"[azar por bloques] train={len(Xtr)} val={len(Xva)} test={len(Xte)} ventanas")
    preds = evaluar_ml(np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva]), Xte, yte)
    preds.update(evaluar_dl(Xtr, ytr, Xva, yva, Xte, cod))
    for m, yp in preds.items():
        res.append({"modelo": m, "evaluacion": "azar_bloques", "test": "bloques", **metricas(yte, yp)})
        cms[(m, "azar_bloques")] = confusion_matrix(yte, yp, labels=clases)
        print(f"  {m:20s} F1={res[-1]['f1']:.3f}")

    # ---------------- 2) por sujeto (LOSO)
    sujetos = sorted({f[2] for f in filas})
    for s_test in sujetos:
        tr = [f for f in filas if f[2] != s_test]; te = [f for f in filas if f[2] == s_test]
        Xa, ya = juntar(tr); Xte, yte = juntar(te)
        idx = rng.permutation(len(Xa)); nva = int(.15 * len(Xa))
        Xva, yva, Xtr, ytr = Xa[idx[:nva]], ya[idx[:nva]], Xa[idx[nva:]], ya[idx[nva:]]
        print(f"[por sujeto] entrena con {[s for s in sujetos if s != s_test]}, prueba con {s_test}: {len(Xte)} ventanas")
        preds = evaluar_ml(Xa, ya, Xte, yte)
        preds.update(evaluar_dl(Xtr, ytr, Xva, yva, Xte, cod))
        for m, yp in preds.items():
            res.append({"modelo": m, "evaluacion": "por_sujeto", "test": s_test, **metricas(yte, yp)})
            cms[(m, "por_sujeto")] = cms.get((m, "por_sujeto"), 0) + confusion_matrix(yte, yp, labels=clases)
            print(f"  {m:20s} F1={res[-1]['f1']:.3f}")

    t = pd.DataFrame(res); t.to_csv(SALIDA / "metricas_sin_fuga.csv", index=False, float_format="%.4f")
    resumen = t.groupby(["modelo", "evaluacion"])[["accuracy", "precision", "recall", "f1"]].mean().unstack()
    resumen.to_csv(SALIDA / "tabla_resumen.csv", float_format="%.4f")
    print("\n=== F1 macro (por sujeto = promedio de los folds, uno por persona) ===")
    print(resumen["f1"].round(3).to_string())

    import json
    json.dump({"clases": clases, **{f"{m}|{ev}": np.asarray(cm).tolist() for (m, ev), cm in cms.items()}},
              open(SALIDA / "matrices_confusion.json", "w"), indent=1)
    # matrices de confusión
    modelos = list(dict.fromkeys(t["modelo"]))
    for ev in ["azar_bloques", "por_sujeto"]:
        fig, axs = plt.subplots(2, 3, figsize=(11, 7))
        for ax, m in zip(axs.ravel(), modelos):
            cm = cms[(m, ev)]; cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(clases)):
                for j in range(len(clases)):
                    ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cmn[i, j] > .5 else "black")
            f1 = t[(t.modelo == m) & (t.evaluacion == ev)]["f1"].mean()
            ax.set_title(f"{m} (F1={f1:.2f})"); ax.set_xticks(range(len(clases))); ax.set_yticks(range(len(clases)))
            ax.set_xticklabels(clases, rotation=45); ax.set_yticklabels(clases)
        fig.suptitle(f"Matrices de confusión - {ev}"); fig.tight_layout()
        fig.savefig(SALIDA / f"matrices_{ev}.png", dpi=110); plt.close(fig)
    print(f"\nGuardado en {SALIDA}/")


if __name__ == "__main__":
    main()
