"""Agrupa las 69 estaciones segun su patron de demanda y guarda resultados.

Uso:
    python -m src.agrupar          # k = 4 (elegido con el codo y la interpretacion)
    python -m src.agrupar --k 3

Salidas en resultados/: grupos_estaciones.csv, evaluacion_k.csv, resumen.json y figuras.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from . import modelos as m  # noqa: E402

RES = m.RAIZ / "resultados"
COLORES = ["#1f4e79", "#C9A227", "#b03a2e", "#4f8a3c", "#7a4fa0", "#888888", "#2a9d8f", "#e76f51"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    k = ap.parse_args(argv).k
    RES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    est, val = m.cargar()
    X = m.variables_por_estacion(val)
    Z = m.escalar(X)
    print(f"Estaciones: {len(X)} | variables por estacion: {X.shape[1]}")

    ev = m.evaluar_k(Z)
    ev.to_csv(RES / "evaluacion_k.csv", index=False)
    print("\nEleccion del numero de grupos (K-means):\n", ev.round(3).to_string(index=False))

    km = m.kmeans(Z, k)
    jer = m.jerarquico(Z, k)
    nombres = {int(g): n for g, n in m.nombrar_grupos(X, km.labels_).items()}
    tipos = est.set_index("estacion").loc[X.index, "tipo_oculto"]
    ari_km = m.acuerdo_con_tipo_oculto(km.labels_, tipos)
    ari_jer = m.acuerdo_con_tipo_oculto(jer, tipos)
    ari_km_jer = m.acuerdo_con_tipo_oculto(km.labels_, jer)

    out = X.copy()
    out["grupo"] = km.labels_
    out["nombre_grupo"] = out.grupo.map(nombres)
    out["grupo_jerarquico"] = jer
    out = out.join(est.set_index("estacion")[["zona", "troncales"]])
    out.round(3).to_csv(RES / "grupos_estaciones.csv", encoding="utf-8")

    print(f"\nK-means con k = {k}:")
    for g in sorted(nombres):
        miembros = out[out.grupo == g].index.tolist()
        print(f"  Grupo {g} - {nombres[g]} ({len(miembros)}): {', '.join(miembros[:8])}{' ...' if len(miembros) > 8 else ''}")
    print(f"\nAcuerdo K-means vs. jerarquico (ARI): {ari_km_jer:.3f}")
    print(f"Acuerdo con el tipo oculto de la simulacion (ARI): K-means {ari_km:.3f}, jerarquico {ari_jer:.3f}")

    resumen = {
        "k": k, "n_estaciones": int(len(X)), "n_variables": int(X.shape[1]),
        "evaluacion_k": ev.round(4).to_dict(orient="records"),
        "grupos": {nombres[g]: int((km.labels_ == g).sum()) for g in nombres},
        "ARI_kmeans_vs_jerarquico": round(ari_km_jer, 4),
        "ARI_kmeans_vs_tipo_oculto": round(ari_km, 4),
        "ARI_jerarquico_vs_tipo_oculto": round(ari_jer, 4),
        "tabla_cruzada": pd.crosstab(tipos, out.nombre_grupo).to_dict(),
    }
    (RES / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- figura 1: codo y silueta
    fig, a1 = plt.subplots(figsize=(6.4, 3.6))
    a1.plot(ev.k, ev.inercia, "o-", color=COLORES[0], label="Inercia (codo)")
    a1.set_xlabel("Número de grupos k"); a1.set_ylabel("Inercia")
    a2 = a1.twinx(); a2.plot(ev.k, ev.silueta, "s--", color=COLORES[1], label="Silueta")
    a2.set_ylabel("Coeficiente de silueta"); a2.spines["top"].set_visible(False)
    a1.axvline(k, color=COLORES[2], ls=":", label=f"k elegido = {k}")
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper right"); a1.set_title("Elección del número de grupos")
    fig.tight_layout(); fig.savefig(RES / "fig_codo_silueta.png", dpi=200); plt.close(fig)

    # --- figura 2: perfil promedio de cada grupo
    horas = list(range(5, 23))
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for g in sorted(nombres):
        perfil = out[out.grupo == g][[f"p{h:02d}" for h in horas]].mean()
        ax.plot(horas, perfil.values, marker="o", lw=2, color=COLORES[g], label=f"{g}: {nombres[g]}")
    ax.set_xticks(horas); ax.set_xlabel("Hora"); ax.set_ylabel("% de las entradas del día hábil")
    ax.set_title("Perfil de demanda promedio de cada grupo"); ax.legend(fontsize=7.5); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RES / "fig_perfiles.png", dpi=200); plt.close(fig)

    # --- figura 3: PCA en 2D
    pca = PCA(n_components=2, random_state=m.SEMILLA)
    P = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for g in sorted(nombres):
        sel = km.labels_ == g
        ax.scatter(P[sel, 0], P[sel, 1], s=40, color=COLORES[g], label=nombres[g])
    for i, nombre in enumerate(X.index):
        if nombre in ("Portal de Usme", "Heroes", "Calle 72", "Universidad Nacional", "Calle 100", "Molinos", "Campin", "Calle 26"):
            ax.annotate(nombre, P[i], fontsize=7, xytext=(4, 3), textcoords="offset points")
    v = pca.explained_variance_ratio_
    ax.set_xlabel(f"Componente 1 ({v[0]:.0%} de la variación)"); ax.set_ylabel(f"Componente 2 ({v[1]:.0%})")
    ax.set_title("Estaciones en dos dimensiones (PCA), coloreadas por grupo"); ax.legend(fontsize=7.5); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RES / "fig_pca.png", dpi=200); plt.close(fig)
    resumen["varianza_pca_2d"] = [round(float(x), 4) for x in v]
    (RES / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- figura 4: dendrograma
    fig, ax = plt.subplots(figsize=(11, 4.6))
    dendrogram(linkage(Z, method="ward"), labels=list(X.index), leaf_rotation=90, leaf_font_size=7,
               color_threshold=None, ax=ax)
    ax.set_title("Dendrograma del agrupamiento jerárquico (Ward)"); ax.set_ylabel("Distancia")
    fig.tight_layout(); fig.savefig(RES / "fig_dendrograma.png", dpi=200); plt.close(fig)

    # --- figura 5: mapa de la red coloreado por grupo
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    for g in sorted(nombres):
        sel = out[out.grupo == g]
        e = est.set_index("estacion").loc[sel.index]
        ax.scatter(e.carrera_aprox, e.calle_aprox, s=45, color=COLORES[g], label=nombres[g])
    ax.invert_xaxis(); ax.set_xlabel("Carrera (aprox.)"); ax.set_ylabel("Calle (aprox.; negativo = sur)")
    ax.set_title("Grupos sobre la red simplificada"); ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RES / "fig_mapa.png", dpi=200); plt.close(fig)
    print("\nArchivos guardados en resultados/")


if __name__ == "__main__":
    main()
