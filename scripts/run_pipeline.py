"""Punto de entrada: python scripts/run_pipeline.py"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from visitantes.pipeline import ejecutar  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(RAIZ / "config/config.yaml"))
    ruta = Path(ap.parse_args().config).resolve()
    os.chdir(RAIZ)
    warnings.filterwarnings("ignore", message="Stochastic Optimizer")
    cfg = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    resumen, cv, val, pru, sitios, imp = ejecutar(cfg)
    print("\nRMSE validación cruzada:\n", cv.sort_values().round(2))
    print("\nValidación:\n", val.round(3).to_string())
    print("\nPrueba:\n", pru.round(3).to_string())
    print("\nPor sitio:\n", sitios.round(3).to_string(index=False))
    print("\nImportancia:\n", imp.head(4).round(2).to_string(index=False))
    print("\nModelo seleccionado:", resumen["modelo_seleccionado"])
    print("Hiperparámetros:", resumen["hiperparametros"])
    print("Residuos:", resumen["diagnostico_residuos"])
    print("EDA:", resumen["eda"])
