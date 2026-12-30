"""Residuos, multicolinealidad, atípicos e importancia por permutación."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance


def atipicos_iqr(panel):
    out = {}
    for sitio, g in panel.groupby("NOM_MUSEO"):
        q1, q3 = g.visitantes.quantile([0.25, 0.75])
        r = q3 - q1
        out[sitio] = int(((g.visitantes < q1 - 1.5 * r) | (g.visitantes > q3 + 1.5 * r)).sum())
    return out


def vif(X):
    Z = (X - X.mean()) / X.std()
    inv = np.linalg.pinv(np.corrcoef(Z.to_numpy(), rowvar=False))
    return dict(zip(X.columns, np.diag(inv).round(2).tolist()))


def durbin_watson(e):
    return float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))


def breusch_pagan(e, explicativas):
    """Versión LM de Koenker: n·R² de regresar e² sobre las explicativas."""
    A = np.column_stack([np.ones(len(e)), explicativas])
    u = e ** 2
    ajuste = A @ np.linalg.lstsq(A, u, rcond=None)[0]
    r2 = 1 - np.sum((u - ajuste) ** 2) / np.sum((u - u.mean()) ** 2)
    lm = len(e) * r2
    return float(lm), float(stats.chi2.sf(lm, A.shape[1] - 1))


def residuos(prueba, pred):
    e = prueba.visitantes.to_numpy(float) - pred
    w, p_w = stats.shapiro(e)
    lm, p_lm = breusch_pagan(e, pred)
    dw = {s: durbin_watson(e[(prueba.NOM_MUSEO == s).to_numpy()])
          for s in prueba.NOM_MUSEO.unique()}
    return {"media": float(e.mean()), "shapiro_W": float(w), "shapiro_p": float(p_w),
            "breusch_pagan_LM": lm, "breusch_pagan_p": p_lm, "durbin_watson": dw}


def importancia(modelo, X, y, repeticiones, semilla):
    r = permutation_importance(modelo, X, y, n_repeats=repeticiones, random_state=semilla,
                               scoring="neg_root_mean_squared_error")
    return (pd.DataFrame({"variable": X.columns, "aumento_RMSE": r.importances_mean,
                          "desv": r.importances_std})
            .sort_values("aumento_RMSE", ascending=False))
