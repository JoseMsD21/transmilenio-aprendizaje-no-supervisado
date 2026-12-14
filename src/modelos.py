"""Variables por estacion y modelos de agrupamiento (aprendizaje no supervisado).

A partir de las validaciones horarias se construye una fila por estacion:
  - p05 ... p22: porcentaje de las entradas de un dia habil que ocurre en cada hora
    (la FORMA de la demanda, sin importar si la estacion es grande o pequena)
  - log_entradas_dia: tamano de la estacion (logaritmo de las entradas diarias)
  - razon_fin_semana: entradas de fin de semana / entradas de dia habil

Modelos: K-means (Palma Mendez, 2008, cap. 16) y agrupamiento jerarquico
aglomerativo de Ward. No se usa ninguna etiqueta para entrenar.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
SEMILLA = 2026


def cargar():
    est = pd.read_csv(RAIZ / "datos" / "estaciones.csv")
    val = pd.read_csv(RAIZ / "datos" / "validaciones_muestra.csv")
    return est, val


def variables_por_estacion(val: pd.DataFrame) -> pd.DataFrame:
    habil = val[val.fin_de_semana == 0]
    finde = val[val.fin_de_semana == 1]
    por_hora = habil.groupby(["estacion", "hora"]).entradas.mean().unstack("hora")
    forma = por_hora.div(por_hora.sum(axis=1), axis=0) * 100
    forma.columns = [f"p{h:02d}" for h in forma.columns]
    dia_habil = habil.groupby(["estacion", "fecha"]).entradas.sum().groupby("estacion").mean()
    dia_finde = finde.groupby(["estacion", "fecha"]).entradas.sum().groupby("estacion").mean()
    X = forma.copy()
    X["log_entradas_dia"] = np.log10(dia_habil)
    X["razon_fin_semana"] = dia_finde / dia_habil
    return X


def escalar(X: pd.DataFrame) -> np.ndarray:
    return StandardScaler().fit_transform(X)


def kmeans(Z, k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=20, random_state=SEMILLA).fit(Z)


def jerarquico(Z, k: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)


def evaluar_k(Z, ks=range(2, 9)) -> pd.DataFrame:
    filas = []
    for k in ks:
        km = kmeans(Z, k)
        filas.append({"k": k, "inercia": km.inertia_, "silueta": silhouette_score(Z, km.labels_)})
    return pd.DataFrame(filas)


def nombrar_grupos(X: pd.DataFrame, etiquetas) -> dict:
    """Pone un nombre a cada grupo segun la forma de su demanda (interpretacion)."""
    df = X.assign(grupo=etiquetas)
    med = df.groupby("grupo").mean()
    manana = med[["p05", "p06", "p07", "p08"]].sum(axis=1)
    tarde = med[["p16", "p17", "p18", "p19"]].sum(axis=1)
    nombres = {}
    grande = med.log_entradas_dia.idxmax()
    nombres[grande] = "Portales e intercambios (alta demanda, dos picos)"
    resto = [g for g in med.index if g != grande]
    for g in resto:
        if manana[g] > tarde[g] * 1.6:
            nombres[g] = "Residenciales (pico de la mañana)"
        elif tarde[g] > manana[g] * 1.6:
            nombres[g] = "Destinos laborales (pico de la tarde)"
        else:
            nombres[g] = "Mixtas o universitarias (demanda repartida)"
    return nombres


def acuerdo_con_tipo_oculto(etiquetas, tipos) -> float:
    return adjusted_rand_score(tipos, etiquetas)
