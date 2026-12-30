"""4. Partición cronológica por meses y folds expansivos."""
import numpy as np


def particion(d, cfg):
    """Los dos sitios de un mismo mes quedan siempre en el mismo bloque."""
    meses = np.sort(d.fecha.unique())
    n_ent = int(len(meses) * cfg["entrenamiento"])
    n_val = int(len(meses) * cfg["validacion"])
    bloques = (meses[:n_ent], meses[n_ent:n_ent + n_val], meses[n_ent + n_val:])
    return tuple(d[d.fecha.isin(b)].reset_index(drop=True) for b in bloques)


def folds_expansivos(ent, cfg):
    """Cada fold entrena con el pasado y valida con los meses siguientes."""
    meses = np.sort(ent.fecha.unique())
    n, k = cfg["meses_por_fold"], cfg["folds"]
    folds = []
    for i in range(k):
        corte = len(meses) - (k - i) * n
        i_ent = np.where(ent.fecha.isin(meses[:corte]))[0]
        i_val = np.where(ent.fecha.isin(meses[corte:corte + n]))[0]
        folds.append((i_ent, i_val))
    return folds
