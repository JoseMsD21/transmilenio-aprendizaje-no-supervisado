"""Consulta el grupo de una estacion y las estaciones con demanda mas parecida.

Requiere haber corrido antes:  python -m src.agrupar

Ejemplo:
    python -m src.consultar --estacion "Calle 72"
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from red.busqueda import SistemaRutas

from . import modelos as m


def consultar(nombre: str, n_parecidas: int = 5) -> dict:
    est = SistemaRutas().resolver_nombre(nombre)          # acepta nombres sin tildes y sugiere si no existe
    tabla = pd.read_csv(m.RAIZ / "resultados" / "grupos_estaciones.csv", index_col=0)
    cols = [c for c in tabla.columns if c.startswith("p")] + ["log_entradas_dia", "razon_fin_semana"]
    Z = pd.DataFrame(m.escalar(tabla[cols]), index=tabla.index)
    dist = np.sqrt(((Z - Z.loc[est]) ** 2).sum(axis=1)).drop(est).sort_values()
    fila = tabla.loc[est]
    horas = [c for c in tabla.columns if c.startswith("p")]
    return {"estacion": est, "grupo": int(fila.grupo), "nombre_grupo": fila.nombre_grupo,
            "hora_pico": int(fila[horas].astype(float).idxmax()[1:]),
            "entradas_dia_habil": int(round(10 ** fila.log_entradas_dia)),
            "parecidas": list(dist.index[:n_parecidas])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--estacion", required=True)
    r = consultar(ap.parse_args(argv).estacion)
    print(f"Estacion: {r['estacion']}")
    print(f"  Grupo {r['grupo']}: {r['nombre_grupo']}")
    print(f"  Hora de mas entradas: {r['hora_pico']}:00 | entradas en un dia habil: {r['entradas_dia_habil']:,}")
    print(f"  Estaciones con demanda mas parecida: {', '.join(r['parecidas'])}")


if __name__ == "__main__":
    main()
