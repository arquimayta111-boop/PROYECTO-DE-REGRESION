"""Pruebas contra la fuga de datos. Ejecutar con: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from visitantes.features import CATEGORICAS, crear_variables, numericas  # noqa: E402
from visitantes.ingest import cargar  # noqa: E402
from visitantes.models import construir  # noqa: E402
from visitantes.panel import construir_panel, filtrar  # noqa: E402
from visitantes.split import folds_expansivos, particion  # noqa: E402


@pytest.fixture(scope="module")
def datos():
    cfg = yaml.safe_load((RAIZ / "config/config.yaml").read_text(encoding="utf-8"))
    cfg["datos"]["ruta"] = str(RAIZ / cfg["datos"]["ruta"])
    sub = filtrar(cargar(cfg["datos"]), cfg["datos"]["departamento"])
    panel = construir_panel(sub)
    return cfg, panel, crear_variables(panel, cfg["variables"])


def test_el_futuro_no_cambia_las_variables(datos):
    cfg, panel, matriz = datos
    corte = panel.fecha.sort_values().unique()[-12]
    alterado = panel.copy()
    alterado.loc[alterado.fecha >= corte, "visitantes"] += 100_000
    nueva = crear_variables(alterado, cfg["variables"])
    cols = numericas(cfg["variables"])
    # Hasta el mes del corte (incluido) las variables deben ser idénticas.
    np.testing.assert_allclose(matriz.loc[matriz.fecha <= corte, cols],
                               nueva.loc[nueva.fecha <= corte, cols])


def test_particion_cronologica_sin_meses_compartidos(datos):
    cfg, _, matriz = datos
    ent, val, pru = particion(matriz, cfg["particion"])
    assert ent.fecha.max() < val.fecha.min()
    assert val.fecha.max() < pru.fecha.min()
    assert len(ent) + len(val) + len(pru) == len(matriz)


def test_folds_validan_despues_de_entrenar(datos):
    cfg, _, matriz = datos
    ent, _, _ = particion(matriz, cfg["particion"])
    for i_ent, i_val in folds_expansivos(ent, cfg["particion"]):
        assert ent.fecha.iloc[i_ent].max() < ent.fecha.iloc[i_val].min()


def test_escalamiento_ajustado_solo_con_entrenamiento(datos):
    cfg, _, matriz = datos
    ent, _, _ = particion(matriz, cfg["particion"])
    num = numericas(cfg["variables"])
    modelo = construir("RLM", num, CATEGORICAS, cfg)
    modelo.fit(ent[num + CATEGORICAS], ent.visitantes)
    escalador = modelo.named_steps["pre"].named_transformers_["num"].named_steps["escalar"]
    np.testing.assert_allclose(escalador.mean_, ent[num].mean())
