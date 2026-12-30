"""3. Variables temporales: solo usan meses ANTERIORES al mes objetivo."""
import numpy as np

CATEGORICAS = ["NOM_MUSEO"]


def numericas(cfg):
    return (["month_sin", "month_cos", "quarter", "year_idx"]
            + [f"lag_{k}" for k in cfg["rezagos"]]
            + [f"rolling_mean_{cfg['ventana']}", f"rolling_std_{cfg['ventana']}"])


def crear_variables(panel, cfg):
    d = panel.sort_values(["NOM_MUSEO", "fecha"]).copy()
    d["month_sin"] = np.sin(2 * np.pi * d.COD_MES / 12)
    d["month_cos"] = np.cos(2 * np.pi * d.COD_MES / 12)
    d["quarter"] = (d.COD_MES - 1) // 3 + 1
    d["year_idx"] = (d.ANIO - cfg["anio_origen"]) * 12 + d.COD_MES - 1
    serie = d.groupby("NOM_MUSEO").visitantes
    for k in cfg["rezagos"]:
        d[f"lag_{k}"] = serie.shift(k)
    v = cfg["ventana"]
    d[f"rolling_mean_{v}"] = serie.transform(lambda s: s.shift(1).rolling(v).mean())
    d[f"rolling_std_{v}"] = serie.transform(lambda s: s.shift(1).rolling(v).std())
    return d.dropna(subset=numericas(cfg)).reset_index(drop=True)
