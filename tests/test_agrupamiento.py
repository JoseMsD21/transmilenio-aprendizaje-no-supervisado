"""Pruebas automaticas del componente de agrupamiento. Ejecutar: python -m pytest -v"""
import json

import numpy as np
import pandas as pd
import pytest

from src import consultar as c
from src import generar_datos as g
from src import modelos as m


@pytest.fixture(scope="module")
def datos():
    return m.cargar()


@pytest.fixture(scope="module")
def X(datos):
    return m.variables_por_estacion(datos[1])


def test_datos_completos(datos):
    est, val = datos
    assert len(est) == 69
    assert len(val) == 69 * g.N_DIAS * len(g.HORAS)
    assert val.isna().sum().sum() == 0 and (val.entradas >= 0).all()


def test_generador_reproducible():
    _, a = g.simular(semilla=5)
    _, b = g.simular(semilla=5)
    _, d = g.simular(semilla=6)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(d)


def test_perfil_suma_100(X):
    horas = [col for col in X.columns if col.startswith("p")]
    assert np.allclose(X[horas].sum(axis=1), 100)


def test_modelo_no_usa_el_tipo_oculto(X):
    assert "tipo_oculto" not in X.columns
    assert X.shape == (69, 20)


def test_escalado_media_cero(X):
    Z = m.escalar(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)


def test_kmeans_reproducible(X):
    Z = m.escalar(X)
    assert (m.kmeans(Z, 4).labels_ == m.kmeans(Z, 4).labels_).all()


def test_inercia_baja_al_subir_k(X):
    ev = m.evaluar_k(m.escalar(X))
    assert (np.diff(ev.inercia) < 0).all()


def test_kmeans_y_jerarquico_coinciden(X):
    Z = m.escalar(X)
    assert m.acuerdo_con_tipo_oculto(m.kmeans(Z, 4).labels_, m.jerarquico(Z, 4)) > 0.8


def test_descubre_los_tipos_ocultos(datos, X):
    est, _ = datos
    tipos = est.set_index("estacion").loc[X.index, "tipo_oculto"]
    assert m.acuerdo_con_tipo_oculto(m.kmeans(m.escalar(X), 4).labels_, tipos) > 0.8


def test_resultados_guardados():
    r = json.loads((m.RAIZ / "resultados" / "resumen.json").read_text(encoding="utf-8"))
    assert r["k"] == 4 and sum(r["grupos"].values()) == 69


def test_consulta_portal_y_nombres_sin_tilde():
    r = c.consultar("portal de usme")
    assert r["estacion"] == "Portal de Usme"
    assert "Portales" in r["nombre_grupo"]
    assert len(r["parecidas"]) == 5 and "Portal de Usme" not in r["parecidas"]


def test_consulta_estacion_inexistente():
    with pytest.raises(ValueError):
        c.consultar("Estacion Inventada")
