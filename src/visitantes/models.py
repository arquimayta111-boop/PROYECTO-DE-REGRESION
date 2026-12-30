"""5. Preprocesamiento encapsulado + los cinco regresores."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


class Conteo(RegressorMixin, BaseEstimator):
    """Reescala el objetivo (útil en la red) y recorta las predicciones en 0."""

    def __init__(self, modelo=None, escala=1.0):
        self.modelo = modelo
        self.escala = escala

    def fit(self, X, y):
        self.modelo_ = clone(self.modelo).fit(X, np.asarray(y, dtype=float) / self.escala)
        return self

    def predict(self, X):
        return np.clip(self.modelo_.predict(X) * self.escala, 0, None)


def _estimador(nombre, semilla):
    return {
        "RLM": LinearRegression(),
        "KNNR": KNeighborsRegressor(),
        "DTR": DecisionTreeRegressor(random_state=semilla),
        "RFR": RandomForestRegressor(random_state=semilla),
        "ANNR": MLPRegressor(random_state=semilla),
    }[nombre]


def construir(nombre, numericas, categoricas, cfg, params=None):
    pre = ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="median")),
                          ("escalar", StandardScaler())]), numericas),
        ("cat", Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categoricas),
    ])
    estimador = _estimador(nombre, cfg["semilla"]).set_params(**(params or {}))
    escala = cfg["escala_objetivo_annr"] if nombre == "ANNR" else 1.0
    return Pipeline([("pre", pre), ("reg", Conteo(estimador, escala))])
