"""Análisis exploratorio."""
from .diagnostics import atipicos_iqr, vif


def descriptivos(panel):
    f = {"n": "size", "total": "sum", "media": "mean", "mediana": "median",
         "desv": "std", "min": "min", "max": "max"}
    t = panel.groupby("NOM_MUSEO").visitantes.agg(**f)
    t.loc["Total"] = panel.visitantes.agg(list(f.values())).to_numpy()
    t["ceros"] = [int(((panel.NOM_MUSEO == s) & (panel.visitantes == 0)).sum())
                  for s in t.index[:-1]] + [int((panel.visitantes == 0).sum())]
    return t


def resumen(panel, matriz, numericas):
    return {"atipicos_IQR": atipicos_iqr(panel),
            "corr_lag1_media_movil": float(matriz.lag_1.corr(matriz.rolling_mean_3)),
            "VIF": vif(matriz[numericas])}
