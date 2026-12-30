"""1. Ingesta y auditoría del CSV oficial de SISMUS."""
import hashlib
from pathlib import Path

import pandas as pd

CLAVE = ["NOM_MUSEO", "ANIO", "COD_MES", "NOM_TIPO"]
CONTEOS = ["TOTAL", "TOTAL_PAGANTES", "TOTAL_NOPAGANTES"]
REQUERIDAS = ["FECHA_CORTE", "NOM_DPTO", *CLAVE, *CONTEOS]


def huella(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def cargar(cfg):
    ruta = Path(cfg["ruta"])
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el CSV en {ruta}")
    df = pd.read_csv(ruta, sep=cfg["separador"], encoding=cfg["codificacion"])
    faltan = set(REQUERIDAS) - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas en el CSV: {sorted(faltan)}")
    for c in CONTEOS:
        if not pd.api.types.is_integer_dtype(df[c]):
            raise TypeError(f"La columna {c} debe ser entera")
    return df


def auditar(df, sub, cfg):
    """Controles de calidad. `sub` es el subconjunto del departamento."""
    def discrepancias(sufijo, total, con_boletos):
        cols = [f"{g}_{sufijo}" for g in ("ADU", "EST", "NIN")]
        if con_boletos:
            cols += [c for c in sub.columns if c.endswith(f"BOLESP{sufijo}")]
        return int((sub[cols].sum(axis=1) != sub[total]).sum())

    sha = huella(cfg["ruta"])
    return {
        "sha256": sha,
        "sha256_coincide": sha == cfg["sha256"],
        "filas_archivo": len(df),
        "columnas": df.shape[1],
        "filas_departamento": len(sub),
        "celdas_faltantes": int(sub.isna().sum().sum()),
        "duplicados_exactos": int(sub.duplicated().sum()),
        "claves_repetidas": int(sub.duplicated(CLAVE).sum()),
        "conteos_negativos": int((sub[CONTEOS] < 0).sum().sum()),
        "total_inconsistente": int(
            (sub.TOTAL != sub.TOTAL_PAGANTES + sub.TOTAL_NOPAGANTES).sum()),
        "discrepancias_pagantes_sin_boletos_especiales":
            discrepancias("PAGANTES", "TOTAL_PAGANTES", False),
        "discrepancias_nopagantes_sin_boletos_especiales":
            discrepancias("NOPAGANTES", "TOTAL_NOPAGANTES", False),
        "discrepancias_pagantes_con_boletos_especiales":
            discrepancias("PAGANTES", "TOTAL_PAGANTES", True),
        "discrepancias_nopagantes_con_boletos_especiales":
            discrepancias("NOPAGANTES", "TOTAL_NOPAGANTES", True),
    }
