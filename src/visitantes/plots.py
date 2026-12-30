"""Figuras del informe."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _guardar(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


def evolucion(panel, ruta):
    sitios = panel.NOM_MUSEO.unique()
    fig, ejes = plt.subplots(len(sitios), 1, figsize=(10, 5), sharex=True)
    for ax, s in zip(ejes, sitios):
        g = panel[panel.NOM_MUSEO == s]
        ax.plot(g.fecha, g.visitantes)
        ax.set_title(s); ax.set_ylabel("Visitantes")
    _guardar(fig, ruta)


def rmse_modelos(cv, val, pru, ruta):
    nombres = list(val.index)
    x = np.arange(len(nombres))
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (etq, v) in enumerate([("CV temporal", cv), ("Validación", val.RMSE), ("Prueba", pru.RMSE)]):
        ax.bar(x + (i - 1) * 0.27, v.loc[nombres], 0.27, label=etq)
    ax.set_xticks(x, nombres); ax.set_ylabel("RMSE (visitantes)"); ax.legend()
    _guardar(fig, ruta)


def real_vs_predicho(pred, ruta):
    sitios = pred.NOM_MUSEO.unique()
    fig, ejes = plt.subplots(len(sitios), 1, figsize=(9, 6), sharex=True)
    for ax, s in zip(ejes, sitios):
        g = pred[pred.NOM_MUSEO == s]
        ax.plot(g.fecha, g.visitantes, "k-o", ms=3, label="Real")
        ax.plot(g.fecha, g.prediccion, "--s", ms=3, label="Predicho")
        ax.set_title(s); ax.legend()
    _guardar(fig, ruta)


def importancia(tabla, ruta):
    t = tabla.head(4).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(t.variable, t.aumento_RMSE, xerr=t.desv)
    ax.set_xlabel("Aumento medio del RMSE al permutar")
    _guardar(fig, ruta)
