# Predicción mensual de visitantes en Cutimbo y Sillustani (Puno) con modelos de regresión

Proyecto Integrador — *Introducción a la Ciencia de Datos*
Universidad Nacional del Altiplano · Escuela Profesional de Ingeniería Artificial y Ciencia de Datos
Autor: **Arquimede Justo Mayta Gonza**

Pipeline modular y reproducible que, a partir del conjunto abierto **«Visitantes a sitios arqueológicos»**
(Ministerio de Cultura del Perú, SISMUS), construye un panel sitio-mes y compara cinco regresores
(**RLM, KNNR, DTR, RFR, ANNR**) con validación cronológica y sin fuga de datos. Este repositorio es el
código del informe técnico del proyecto.

## Resultado principal

| Modelo seleccionado | Validación (RMSE) | Prueba (R² / RMSE / MAE) | Línea base lag_1 (RMSE prueba) |
|---|---|---|---|
| Random Forest (RFR) | 1 223,30 | 0,9705 / 528,33 / 336,12 | 1 072,56 |

El R² por sitio en prueba es **0,627 en Sillustani** y **−0,621 en Cutimbo**: el modelo es útil en
Sillustani, pero no mejora de forma apreciable a la persistencia en Cutimbo. Detalle en
`resultados_referencia/` y en el informe.

## Estructura

```
├── config/config.yaml          # TODOS los parámetros (semilla, partición, hiperparámetros)
├── data/raw/                   # CSV fuente (huella SHA-256 verificada)
├── src/visitantes/
│   ├── ingest.py               # 1. ingesta y auditoría
│   ├── panel.py                # 2. panel sitio-mes (Nacionales + Extranjeros, una sola vez)
│   ├── features.py             # 3. calendario, rezagos 1/12/24, estadísticos móviles desplazados
│   ├── split.py                # 4. partición cronológica y folds expansivos
│   ├── models.py               # 5. Pipeline: imputación + escalamiento + One-Hot + regresor
│   ├── evaluate.py             # R², MSE, RMSE, MAE, MAPE (sin ceros)
│   ├── diagnostics.py          # residuos, VIF, atípicos IQR, importancia por permutación
│   ├── eda.py · plots.py       # EDA y figuras
│   └── pipeline.py             # orquestador de las etapas
├── scripts/run_pipeline.py     # punto de entrada
├── tests/test_no_leakage.py    # pruebas contra fuga de datos
├── resultados_referencia/      # tablas, figuras y resumen.json de una ejecución de referencia
└── outputs/                    # se genera al ejecutar
```

## Instalación y uso

```bash
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_pipeline.py --config config/config.yaml
pytest -q                                              # pruebas anti-fuga
```

La ejecución completa tarda alrededor de 15 segundos en un computador personal (solo CPU).
Genera en `outputs/`: `tablas/*.csv`, `figuras/*.png` y `resumen.json` (auditoría, EDA, CV, línea base,
diagnóstico de residuos y versiones del entorno).

## Decisiones de diseño

- **Objetivo:** `TOTAL` por sitio y mes; se suman una sola vez las categorías Nacionales y Extranjeros.
  Se usa la columna oficial, sin reconstruirla desde sus componentes.
- **Sin fuga de datos:** rezagos de 1, 12 y 24 meses y ventanas móviles desplazadas un mes; partición
  70/15/15 por meses (los dos sitios de cada mes van al mismo bloque); imputación, codificación y
  escalamiento dentro del `Pipeline` y ajustados solo con entrenamiento; modelo elegido por RMSE de
  validación antes de consultar la prueba.
- **Evaluación final:** tras la selección, cada modelo se reajusta con entrenamiento + validación y se
  evalúa una sola vez en prueba.
- **No negatividad:** las predicciones se recortan en 0 (un conteo de visitantes no puede ser negativo).
- **ANNR:** el objetivo se reescala (÷ 1 000) para que el perceptrón converja.
- **Reproducibilidad:** semilla 42, archivo identificado por `FECHA_CORTE = 20261120` y SHA-256
  `67963828f7333ac7a44da392af116d60f312e7419d85dfd28dc1d6ae248fda24`.

## Correspondencia con el informe

| Sección del informe | Salida del pipeline |
|---|---|
| 2.2 Auditoría (Tabla 2) | `resumen.json → auditoria` |
| 2.5 Partición (Tabla 4) | `tablas/particion.csv` |
| 3.1 EDA (Tablas 8 y 9, Figura 2) | `tablas/eda_descriptivos.csv`, `figuras/fig2_evolucion.png`, `resumen.json → eda` |
| 3.2 CV temporal (Tabla 10) | `tablas/cv_temporal.csv` |
| 3.3 Validación y prueba (Tabla 11, Figura 3) | `tablas/metricas_validacion.csv`, `metricas_prueba.csv`, `figuras/fig3_rmse_modelos.png` |
| 3.4 Línea base (Tabla 12) | `resumen.json → linea_base_lag1` |
| 3.5 Real vs. predicho (Figura 4) | `figuras/fig4_real_vs_predicho.png`, `tablas/predicciones_prueba.csv` |
| 3.6 Por sitio (Tabla 13) | `tablas/metricas_por_sitio.csv` |
| 3.7 Residuos (Tabla 14) | `resumen.json → diagnostico_residuos` |
| 3.8 Importancia (Tabla 15, Figura 5) | `tablas/importancia_permutacion.csv`, `figuras/fig5_importancia.png` |

## Notas sobre la búsqueda y la auditoría

- **Grilla de Random Forest:** se limita a `max_depth` 5 u 8 con `min_samples_leaf` 2. Una grilla más
  amplia elige otra configuración por validación cruzada y cambia las cifras del RFR.
- **Componentes del total:** las discrepancias de la Tabla 2 (30 en pagantes, 1 en no pagantes) aparecen
  al sumar solo adultos, estudiantes y niños. Al incluir las columnas de boletos especiales
  (`*_BOLESPPAGANTES`, `*_BOLESPNOPAGANTES`) no queda ninguna discrepancia.

## Entorno verificado

Python 3.12.3 · NumPy 2.5.4 · pandas 3.0.6 · SciPy 1.18.1 · scikit-learn 1.9.1.
Con otras versiones de scikit-learn, los modelos con componentes aleatorios (RFR y ANNR) pueden variar
levemente; RLM, KNNR y DTR son deterministas.

## Limitaciones y uso responsable

Solo dos sitios y pronósticos de un paso; sin feriados, clima ni accesibilidad; los ceros de 2020–2022
no se atribuyen a una causa. Los datos son agregados y no personales. Las predicciones deben apoyar, no
reemplazar, el criterio de los gestores, y no ser la única base para restringir acceso ni reducir servicios.

## Datos y referencias

Ministerio de Cultura del Perú (2026). *Visitantes a sitios arqueológicos* [Conjunto de datos].
Plataforma Nacional de Datos Abiertos.
https://www.datosabiertos.gob.pe/dataset/visitantes-sitios-arqueologicos

## Licencia

Código: define aquí la licencia de tu repositorio (por ejemplo, MIT). Los datos pertenecen al Ministerio
de Cultura del Perú y se rigen por los términos de la Plataforma Nacional de Datos Abiertos.
