"""Métricas de evaluación."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metricas(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    nz = y != 0                      # el MAPE no está definido cuando y = 0
    mse = mean_squared_error(y, p)
    return {"R2": r2_score(y, p), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "MAE": mean_absolute_error(y, p),
            "MAPE": float(np.mean(np.abs((y[nz] - p[nz]) / y[nz])) * 100),
            "n": len(y), "n_MAPE": int(nz.sum())}
