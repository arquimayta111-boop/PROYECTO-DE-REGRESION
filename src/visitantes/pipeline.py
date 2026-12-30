"""6-7. Orquestador: búsqueda, selección, evaluación final y reporte."""
import json
import platform
from pathlib import Path

import numpy
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import ParameterGrid

from . import diagnostics, eda, plots
from .evaluate import metricas
from .features import CATEGORICAS, crear_variables, numericas
from .ingest import auditar, cargar
from .models import construir
from .panel import construir_panel, filtrar
from .split import folds_expansivos, particion


def buscar(nombre, ent, folds, num, cfg):
    """Mejor combinación según el RMSE medio en los folds temporales."""
    X, y = ent[num + CATEGORICAS], ent.visitantes
    mejor = (float("inf"), {})
    for params in ParameterGrid(cfg["modelos"][nombre] or {}):
        errores = []
        for i_ent, i_val in folds:
            m = construir(nombre, num, CATEGORICAS, cfg, params)
            m.fit(X.iloc[i_ent], y.iloc[i_ent])
            errores.append(metricas(y.iloc[i_val], m.predict(X.iloc[i_val]))["RMSE"])
        rmse = sum(errores) / len(errores)
        if rmse < mejor[0]:
            mejor = (rmse, params)
    return mejor


def ejecutar(cfg):
    salida = Path(cfg["salida"])
    (salida / "tablas").mkdir(parents=True, exist_ok=True)
    (salida / "figuras").mkdir(exist_ok=True)

    # 1-3. Datos
    df = cargar(cfg["datos"])
    sub = filtrar(df, cfg["datos"]["departamento"])
    auditoria = auditar(df, sub, cfg["datos"])
    panel = construir_panel(sub)
    matriz = crear_variables(panel, cfg["variables"])
    num = numericas(cfg["variables"])
    cols = num + CATEGORICAS

    # 4. Partición
    ent, val, pru = particion(matriz, cfg["particion"])
    folds = folds_expansivos(ent, cfg["particion"])
    pd.DataFrame([{"bloque": n, "meses": b.fecha.nunique(), "filas": len(b),
                   "desde": b.fecha.min().date(), "hasta": b.fecha.max().date()}
                  for n, b in [("entrenamiento", ent), ("validacion", val), ("prueba", pru)]]
                 ).to_csv(salida / "tablas/particion.csv", index=False)

    # 5-6. Búsqueda en entrenamiento y selección en validación
    cv, params, m_val = {}, {}, {}
    for n in cfg["modelos"]:
        cv[n], params[n] = buscar(n, ent, folds, num, cfg)
        m = construir(n, num, CATEGORICAS, cfg, params[n]).fit(ent[cols], ent.visitantes)
        m_val[n] = metricas(val.visitantes, m.predict(val[cols]))
    elegido = min(m_val, key=lambda n: m_val[n]["RMSE"])   # antes de mirar la prueba

    # 7. Reajuste con entrenamiento + validación y evaluación única en prueba
    ent_val = pd.concat([ent, val], ignore_index=True)
    finales, m_pru = {}, {}
    for n in cfg["modelos"]:
        finales[n] = construir(n, num, CATEGORICAS, cfg, params[n]).fit(
            ent_val[cols], ent_val.visitantes)
        m_pru[n] = metricas(pru.visitantes, finales[n].predict(pru[cols]))

    pred = finales[elegido].predict(pru[cols])
    por_sitio = []
    for sitio in pru.NOM_MUSEO.unique():
        k = (pru.NOM_MUSEO == sitio).to_numpy()
        for etq, p in [(elegido, pred), ("lag_1", pru.lag_1.to_numpy())]:
            por_sitio.append({"sitio": sitio, "modelo": etq,
                              **metricas(pru.visitantes[k], p[k])})

    imp = diagnostics.importancia(finales[elegido], pru[cols], pru.visitantes,
                                  cfg["importancia"]["repeticiones"], cfg["semilla"])

    # Tablas
    t_val, t_pru = pd.DataFrame(m_val).T, pd.DataFrame(m_pru).T
    serie_cv = pd.Series(cv, name="RMSE_CV")
    eda.descriptivos(panel).to_csv(salida / "tablas/eda_descriptivos.csv")
    serie_cv.sort_values().to_csv(salida / "tablas/cv_temporal.csv")
    t_val.to_csv(salida / "tablas/metricas_validacion.csv")
    t_pru.to_csv(salida / "tablas/metricas_prueba.csv")
    pd.DataFrame(por_sitio).to_csv(salida / "tablas/metricas_por_sitio.csv", index=False)
    imp.to_csv(salida / "tablas/importancia_permutacion.csv", index=False)
    salida_pred = pru[["NOM_MUSEO", "fecha", "visitantes"]].assign(prediccion=pred)
    salida_pred.to_csv(salida / "tablas/predicciones_prueba.csv", index=False)

    # Figuras
    plots.evolucion(panel, salida / "figuras/fig2_evolucion.png")
    plots.rmse_modelos(serie_cv, t_val, t_pru, salida / "figuras/fig3_rmse_modelos.png")
    plots.real_vs_predicho(salida_pred, salida / "figuras/fig4_real_vs_predicho.png")
    plots.importancia(imp, salida / "figuras/fig5_importancia.png")

    resumen = {
        "auditoria": auditoria,
        "eda": eda.resumen(panel, matriz, num),
        "observaciones": {"panel": len(panel), "modelables": len(matriz)},
        "modelo_seleccionado": elegido,
        "hiperparametros": params,
        "linea_base_lag1": {"validacion": metricas(val.visitantes, val.lag_1),
                            "prueba": metricas(pru.visitantes, pru.lag_1)},
        "diagnostico_residuos": diagnostics.residuos(pru, pred),
        "entorno": {"python": platform.python_version(), "numpy": numpy.__version__,
                    "pandas": pd.__version__, "scipy": scipy.__version__,
                    "scikit-learn": sklearn.__version__},
    }
    (salida / "resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen, serie_cv, t_val, t_pru, pd.DataFrame(por_sitio), imp
