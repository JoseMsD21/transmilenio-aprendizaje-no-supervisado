# TransMilenio: agrupamiento de estaciones por su patrón de demanda

Actividad 4 – Métodos de aprendizaje no supervisado · Inteligencia Artificial · IBERO
Autor: Jose Miguel Silva Díaz

**Video explicativo (máx. 5 min):** [pegar enlace] · **Descripción de los datos:** [docs/Descripcion_datos_Actividad_4.pdf](docs/Descripcion_datos_Actividad_4.pdf) · **Pruebas:** [docs/Pruebas_Actividad_4_Jose_Silva.pdf](docs/Pruebas_Actividad_4_Jose_Silva.pdf)

Este proyecto continúa los de las actividades 2 y 3 ([ruta-transmilenio-ia](https://github.com/JoseMsD21/ruta-transmilenio-ia) y [transmilenio-aprendizaje-supervisado](https://github.com/JoseMsD21/transmilenio-aprendizaje-supervisado)). La pregunta ahora es: **sin decirle al modelo qué tipo de estación es cada una, ¿puede descubrir grupos de estaciones que se comportan igual a lo largo del día?** Saberlo ayuda a programar buses, personal y mantenimiento por grupos y no estación por estación.

Se usan dos métodos de agrupamiento (Palma Méndez, 2008, cap. 16): **K-means** y **agrupamiento jerárquico aglomerativo (Ward)**.

## Estructura

```
datos/        estaciones.csv, validaciones_muestra.csv (34.776 filas), diccionario_datos.csv
red/          red y búsqueda de la Actividad 2 (para leer las estaciones y resolver nombres)
src/
  generar_datos.py   crea la muestra de validaciones por estación, día y hora
  modelos.py         variables por estación, K-means, jerárquico y evaluación
  agrupar.py         elige k, agrupa, nombra los grupos y genera figuras
  consultar.py       grupo de una estación y sus estaciones más parecidas
resultados/   grupos_estaciones.csv, evaluacion_k.csv, resumen.json y figuras
tests/        12 pruebas automáticas
docs/         descripción de los datos y documento de pruebas (PDF)
```

## Comandos

```bash
pip install -r requirements.txt
python -m src.generar_datos                      # muestra de validaciones (semilla 2026)
python -m src.agrupar                            # elige k, agrupa y guarda resultados (k = 4)
python -m src.consultar --estacion "Calle 72"    # grupo y estaciones parecidas
python -m pytest -v                              # 12 pruebas
```

## Resultados

Con k = 4, K-means encontró estos grupos:

| Grupo | Estaciones | Patrón |
|---|---|---|
| Portales e intercambios | 7 | Muchas entradas y dos picos (mañana y tarde) |
| Destinos laborales | 20 | Pico fuerte en la tarde (salida del trabajo) |
| Mixtas o universitarias | 14 | Demanda repartida en el día, con pico al mediodía |
| Residenciales | 28 | Pico fuerte en la mañana (salida de la casa) |

El agrupamiento jerárquico dio exactamente los mismos grupos (ARI = 1,0). La silueta prefería k = 3, pero con 3 grupos se juntan residenciales y portales, que tienen volúmenes muy distintos. Por eso se eligió k = 4, con el codo de la inercia y la interpretación (ver el documento de pruebas).

**Datos simulados:** TransMilenio publica las validaciones de la tarjeta TuLlave, pero aquí se trabajó con una muestra con la misma estructura (ver `docs/Descripcion_datos_Actividad_4.pdf`). Que el modelo recupere los tipos de la simulación muestra que el método funciona; no es una medición del sistema real.
