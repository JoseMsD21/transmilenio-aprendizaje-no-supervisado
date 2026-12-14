"""Genera la muestra de validaciones (entradas) por estacion y hora.

Produce en datos/:
  estaciones.csv             69 estaciones de la red de la Actividad 2
  validaciones_muestra.csv   entradas por estacion, dia y hora (28 dias, 5:00 a 22:00)

Por que simulado: TransMilenio publica las validaciones de la tarjeta TuLlave,
pero los archivos completos no se pudieron descargar en este trabajo. La muestra
tiene la MISMA estructura (fecha, estacion, hora, entradas), asi que el codigo
de agrupamiento sirve igual con los datos reales.

Cada estacion recibe un TIPO OCULTO (residencial, laboral, mixta/universitaria
o portal/intercambio) que define la forma de su demanda en el dia. Ese tipo
NO se entrega al modelo: solo se usa al final para comprobar si el agrupamiento
no supervisado logro descubrirlo por su cuenta.

Uso:  python -m src.generar_datos   (semilla 2026, siempre el mismo archivo)
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from red.busqueda import SistemaRutas

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"
HORAS = list(range(5, 23))
FECHA_INICIO = date(2026, 2, 2)   # lunes
N_DIAS = 28

# --------------------------- SUPUESTOS ---------------------------------------
LABORALES = {"Calle 19", "Calle 22", "Calle 26", "Calle 34", "Avenida 39", "Tercer Milenio",
             "CAD", "Paloquemao", "Avenida El Dorado", "Calle 57", "Calle 63", "Flores",
             "Calle 72", "Calle 76", "Avenida Chile", "Calle 85", "Virrey", "Calle 100",
             "Calle 106", "Pepe Sierra"}
MIXTAS = {"Universidad Nacional", "Calle 45", "Marly", "Campin", "Movistar Arena",
          "Escuela Militar", "7 de Agosto", "La Castellana", "NQS Calle 75", "Carrera 47",
          "Carrera 53", "Polo", "Terminal", "Calle 127"}

# Forma de la demanda en un dia habil (peso relativo de cada hora, 5:00 a 22:00)
PERFILES = {
    #                5   6   7   8   9  10  11  12  13  14  15  16  17  18  19  20  21  22
    "residencial": [9, 16, 14, 8, 4, 3, 3, 3, 3, 3, 3, 4, 5, 5, 4, 3, 2, 1],
    "laboral":     [1, 2, 3, 3, 3, 3, 4, 6, 5, 4, 5, 9, 14, 15, 9, 5, 3, 2],
    "mixta":       [2, 6, 9, 6, 5, 6, 8, 9, 8, 6, 7, 9, 9, 8, 6, 4, 3, 1],
    "portal_intercambio": [8, 13, 13, 8, 5, 4, 4, 5, 5, 4, 5, 7, 11, 12, 8, 5, 3, 2],
}
VOLUMEN_DIARIO = {"residencial": 9000, "laboral": 9000, "mixta": 7000, "portal_intercambio": 30000}
FACTOR_FIN_SEMANA = {"residencial": 0.55, "laboral": 0.30, "mixta": 0.45, "portal_intercambio": 0.65}


def tipo_oculto(fila) -> str:
    if fila.es_portal or fila.es_intercambio:
        return "portal_intercambio"
    if fila.estacion in LABORALES:
        return "laboral"
    if fila.estacion in MIXTAS:
        return "mixta"
    return "residencial"


def tabla_estaciones(sis: SistemaRutas) -> pd.DataFrame:
    filas = []
    for est in sis.estaciones_nombres:
        x, y = sis.coord[est]
        tr = sorted(sis.troncales_de[est])
        filas.append({"estacion": est, "troncales": "|".join(tr), "carrera_aprox": x, "calle_aprox": y,
                      "es_portal": int(est.lower().startswith("portal")), "es_intercambio": int(len(tr) > 1),
                      "zona": "sur" if y < 0 else ("centro" if y <= 45 else "norte")})
    est = pd.DataFrame(filas)
    est["tipo_oculto"] = est.apply(tipo_oculto, axis=1)
    return est


def simular(semilla: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(semilla)
    est = tabla_estaciones(SistemaRutas())
    filas = []
    for _, e in est.iterrows():
        perfil = np.array(PERFILES[e.tipo_oculto], dtype=float)
        perfil /= perfil.sum()
        # cada estacion tiene su propio tamano (unas son mas grandes que otras)
        volumen = VOLUMEN_DIARIO[e.tipo_oculto] * rng.lognormal(0, 0.35)
        # y su perfil se mueve un poco respecto al de su tipo
        perfil_est = perfil * rng.lognormal(0, 0.15, size=len(perfil))
        perfil_est /= perfil_est.sum()
        for d in range(N_DIAS):
            fecha = FECHA_INICIO + timedelta(days=d)
            finde = fecha.weekday() >= 5
            factor_dia = (FACTOR_FIN_SEMANA[e.tipo_oculto] if finde else 1.0) * rng.normal(1, 0.06)
            # el fin de semana la demanda se aplana (menos pico)
            forma = 0.5 * perfil_est + 0.5 / len(perfil_est) if finde else perfil_est
            esperado = volumen * factor_dia * forma
            entradas = rng.poisson(np.clip(esperado, 0, None))
            for h, n in zip(HORAS, entradas):
                filas.append({"fecha": fecha.isoformat(), "dia_semana": fecha.weekday(),
                              "fin_de_semana": int(finde), "estacion": e.estacion, "hora": h,
                              "entradas": int(n)})
    return est, pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semilla", type=int, default=2026)
    a = ap.parse_args(argv)
    est, val = simular(a.semilla)
    DATOS.mkdir(exist_ok=True)
    est.to_csv(DATOS / "estaciones.csv", index=False, encoding="utf-8")
    val.to_csv(DATOS / "validaciones_muestra.csv", index=False, encoding="utf-8")
    print(f"estaciones.csv: {len(est)} filas | validaciones_muestra.csv: {len(val)} filas")
    print(f"entradas totales: {val.entradas.sum():,}")


if __name__ == "__main__":
    main()
