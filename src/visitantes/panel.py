"""2. Filtro por departamento y panel sitio-mes."""
import pandas as pd


def filtrar(df, departamento):
    return df[df.NOM_DPTO == departamento].copy()


def construir_panel(sub):
    """Suma Nacionales + Extranjeros una sola vez por sitio y mes."""
    panel = (sub.groupby(["NOM_MUSEO", "ANIO", "COD_MES"], as_index=False)["TOTAL"]
             .sum().rename(columns={"TOTAL": "visitantes"}))
    panel["fecha"] = pd.to_datetime(dict(year=panel.ANIO, month=panel.COD_MES, day=1))
    panel = panel.sort_values(["NOM_MUSEO", "fecha"]).reset_index(drop=True)
    # Cada sitio debe tener meses consecutivos; si no, los rezagos serían erróneos.
    for sitio, g in panel.groupby("NOM_MUSEO"):
        esperado = pd.date_range(g.fecha.min(), g.fecha.max(), freq="MS")
        if len(esperado) != len(g):
            raise ValueError(f"Hay meses faltantes en {sitio}")
    return panel
