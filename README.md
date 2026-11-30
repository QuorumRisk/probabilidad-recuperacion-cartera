# Quórum Risk. Priorizar la gestión de cartera en mora

Este repositorio tiene dos casos. El principal usa datos públicos reales de UCI (*Default of Credit Card Clients*, Taiwán, 2005). El segundo es una simulación de préstamos generada por un script propio. Ninguno contiene información de clientes ni representa resultados comerciales de Quórum Risk.

## Caso con datos públicos: qué cuentas en mora se recuperan

Entre las 6.818 cuentas que en septiembre de 2005 registraban atraso, ¿cuáles no incumplen el mes siguiente? Es la pregunta de cualquier equipo de cobranza que tiene más cuentas que gestores: a quién llamar primero porque todavía se puede recuperar.

| Muestra de prueba (1.705 cuentas que el modelo nunca vio) | Resultado |
| --- | ---: |
| Tasa de recuperación promedio | 49,7 % |
| Recuperación en el decil con mayor probabilidad | **85,4 %** (IC 95 %: 79,5 % a 90,6 %) |
| Recuperación en el 5 % con mayor probabilidad | **86,1 %** |
| Recuperación en el decil con menor probabilidad | 17,6 % |
| ROC AUC | 0,73 (IC 95 %: 0,70 a 0,75) |
| KS | 0,33 |

Los diez deciles quedan ordenados de mayor a menor recuperación, del 85,4 % al 17,6 %, y la probabilidad estimada sigue a la tasa observada en cada uno.

![Recuperación observada por decil](reports/uci/figuras/deciles.png)

| Decil | Se recuperan | Probabilidad media estimada |
| ---: | ---: | ---: |
| 1 | 85,4 % | 82,4 % |
| 2 | 74,9 % | 75,6 % |
| 3 | 60,8 % | 65,8 % |
| 4 | 59,1 % | 61,6 % |
| 5 | 48,5 % | 53,2 % |
| 6 | 45,9 % | 41,6 % |
| 7 | 41,8 % | 35,0 % |
| 8 | 31,8 % | 31,2 % |
| 9 | 30,6 % | 27,0 % |
| 10 | 17,6 % | 21,3 % |

**Frente a una regla de cobranza.** Gestionar primero a quien tiene menos atraso es lo que haría un equipo sin modelo. En el 10 % que esa regla prioriza se recupera el 73,1 % de las cuentas; en el 10 % que prioriza el modelo, el 85,4 %. Con el mismo esfuerzo, más de 12 de cada 100 gestiones caen en cuentas que sí se recuperan.

**Cómo se construyó.** 49 variables de seis meses de historial (severidad, frecuencia y tendencia de la mora, utilización del cupo y comportamiento de pago), sin variables demográficas. Un gradient boosting elegido entre 16 configuraciones por AUC out-of-fold en cuatro folds, promediado en bolsa y combinado con una regresión logística (peso 0,8 elegido out-of-fold). Partición 75/25 estratificada con semilla 42, fijada antes de mirar resultados; intervalos por 500 remuestreos bootstrap. Código en `src/uci/` y `run_recuperacion_uci.py`; métricas, tabla por deciles y figuras en `reports/uci/`.

**Antes de producción.** El dataset tiene un solo corte en el tiempo. Con datos de una empresa validamos fuera del tiempo con cosechas posteriores, revisamos estabilidad y calibración por segmento y medimos el efecto de la gestión con un diseño experimental.

```bash
python run_recuperacion_uci.py
```

La primera ejecución descarga el ZIP oficial de UCI (DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H), licencia CC BY 4.0) y comprueba su SHA-256. No se redistribuyen los datos.

## Caso simulado: priorizar por saldo curado

Entre cuentas que ya traen 30 o 60 días de atraso, ¿cuáles van a ponerse al día en los próximos tres meses y cuánto saldo representan? El caso muestra el proceso completo que seguimos en un proyecto de cobranza: definir el evento con precisión, congelar la información disponible al momento de decidir, entrenar con las cosechas 2019 y 2020, calibrar con 2021, probar con 2022 y comparar contra reglas que cualquier equipo de cobranza puede aplicar hoy.

## Qué encontramos

- En la cosecha de prueba cura el 71,5 % de las cuentas. En el decil con mayor probabilidad estimada por el gradient boosting cura el 86,6 %.
- Al priorizar el 20 % de la cartera, ordenar por saldo concentra el 41,1 % del saldo que después cura. El mejor modelo llega al 41,4 %.
- Con las variables de esta simulación (contrato, pagos y mora), el modelo no supera de forma relevante a la regla de saldo. En un caso así recomendamos empezar por la regla y enriquecer primero los datos de gestión, como contactos, promesas de pago y pagos parciales. Medir cuándo un modelo empieza a pagar su costo es parte del trabajo, y lo dejamos documentado.

Evidencia: [métricas](reports/metricas.json), [comparación contra reglas](reports/figures/valor_incremental.png) y [resumen técnico](reports/resumen.md).

![Concentración del saldo en cuentas que curan, simulación](reports/figures/valor_capturado.png)

También: [ROC y precisión-recall](reports/figures/discriminacion.png), [calibración](reports/figures/calibracion.png) y [lift](reports/figures/lift.png).

## Cómo se evalúa

El pipeline entrena tres candidatos: una regresión logística, un gradient boosting y una combinación ponderada. La información se corta en el cierre mensual en que la cuenta está en 30 o 60 días de mora y el horizonte son los tres meses siguientes. El peso de la combinación se escoge solo con la validación de 2021; la prueba de 2022 no participa en ninguna decisión.

La métrica de negocio es el saldo, al momento de decidir, de las cuentas que después curan. No mide pesos cobrados, ganancia incremental ni costos de gestión; el ranking por probabilidad de cura multiplicada por saldo es ilustrativo.

## Reproducir desde cero

El entorno de referencia es Python 3.12.14 con las versiones exactas que quedan en `requirements.txt`. En `docs/ENTORNO.md` está el sistema probado, las versiones y qué significa el commit fuente. Instalando ese entorno congelado, los resultados reproducen bit a bit: en una copia limpia con entorno virtual aislado se obtuvieron hashes SHA-256 idénticos para `metricas.json`, `tabla_lift.csv`, `resumen.md` y las cinco figuras. Esa garantía no se extiende a otros sistemas operativos o motores gráficos sin volver a comprobarla.

Desde la raíz del repo:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_demo.py
python -m unittest discover -s tests -v
```

`run_demo.py` crea `data/` solo y escribe ahí `panel_sintetico.csv` y `decisiones_sinteticas.csv` para inspección local. `data/` está en el gitignore y no se publica ningún dato crudo. Lo versionado en `reports/` son agregados, figuras y resúmenes de la simulación.

La semilla es 20261116, con 2.600 créditos originados el 1 de enero de cada cosecha de 2019 a 2022, y 12 cierres mensuales por préstamo. Cambiar la semilla o el tamaño cambia los resultados:

```bash
python run_demo.py --semilla 20261116 --prestamos-por-cosecha 2600
```

## Cómo está organizado

El universo y el target se definen en `docs/DEFINICION_TARGET.md`. El panel sintético y sus reglas están en `src/data/generador.py`, y la preparación de una foto por cuenta con horizonte completo en `src/data/preparacion.py`. Las variables y su razón de negocio están en `docs/FEATURE_ENGINEERING.md`, y el esquema de validación en `docs/VALIDACION.md`. Cada modelo vive en `src/models/` con su código, sus hiperparámetros y su explicación. La evaluación (calibración, discriminación y concentración de saldos) está en `src/evaluacion/`, y las pruebas de invariancia temporal y reproducibilidad en `tests/`.

### Cómo funciona el generador

El generador lleva contabilidad de mora de verdad, no saltos de estado inventados:

1. Los préstamos nacen en enero de 2019, 2020, 2021 o 2022. Sus atributos iniciales (ingreso, DTI, grado, propósito, saldo, plazo y tasa) salen de distribuciones documentadas en el código.
2. En cada cierre se fija la cuota contractual y se lleva el libro de vencidos: lo exigible es el atraso anterior más la cuota del mes, y el atraso al cierre es el máximo entre cero y eso menos lo que pagó el cliente. Se guardan cuota, pago, vencido inicial, exigible y vencido de cierre.
3. El DPD no se sortea. Sale de las cuotas vencidas equivalentes al cierre, en tramos de 30 días (0, 30, 60, 90, 120). Una cuenta solo cura cuando cubre atraso previo y cuota actual. Si paga menos que la cuota se puede deteriorar; si paga al menos la cuota, su atraso no sube. El 120 no es absorbente.
4. El azar vive solo en cuánto paga cada cliente. La probabilidad y el monto del pago dependen del grado, la carga de la cuota, una capacidad latente, un shock mensual y el vencido acumulado; a 2022 se le añadió una tensión ambiental ficticia. El principal y los intereses se actualizan con una regla simplificada, no con un motor contable real, y los buckets de DPD son equivalentes de cuotas impagas, no la antigüedad exacta de la factura más vieja de un sistema de servicing.
5. El ruido evita que la curación sea perfectamente predecible. No se fabrican etiquetas aparte: el target sale de leer los estados futuros reales dentro de la misma simulación.
6. Es un mecanismo inventado para enseñar el pipeline, no calibrado con estadísticas de ninguna institución. No sirve para estimar la mora o la curación de una población real.

### Anti-fuga: qué entra y qué no

El modelo puede ver las características del contrato en originación, el saldo al cierre del mes de decisión, el vencido de ese mes, el DPD de ese mes, el pago observado hasta ahí, las tasas y ratios, y las recencias y tendencias calculadas con hasta seis meses previos.

Quedan fuera de la matriz el identificador, la cosecha, la fecha de decisión, la etiqueta, el saldo curado observado, cualquier mora, pago o saldo de los tres meses futuros, y los shocks y la resiliencia latente del generador. El historial futuro solo se usa para etiquetar y evaluar, nunca para construir variables.

El esquema lo garantiza una lista positiva de columnas. Hay un test que altera a propósito los estados futuros y comprueba que las variables no se muevan. Y una decisión exige tres cierres anteriores consecutivos observados y tres posteriores con DPD conocido; si falta alguno o viene en NaN, la observación queda no etiquetable y se excluye, nunca se rellena como negativa.

### ¿Le gana a una regla simple?

Antes de justificar un score, el caso compara contra dos políticas sin ML. La primera atiende primero los créditos de mayor saldo al cierre. La segunda atiende primero las cuentas en 30 DPD, después las de 60, desempatando por saldo; es ilustrativa, no una política validada en un negocio real.

La métrica común es el porcentaje de exposición en cuentas que curaron que se concentra al priorizar el 20 por ciento de la cartera. En el informe cada modelo se contrasta contra la mejor de esas dos reglas, en puntos porcentuales. Una diferencia observada no es causalidad, ni cobro realizado, ni beneficio económico. [Ver la medición regenerada](reports/resumen.md).

## Alcance y fuentes

No se usó LendingClub, Freddie Mac, Fannie Mae ni ninguna base con restricciones comerciales. Los datos nacen del generador de este proyecto, así que no hay descarga, redistribución ni transformación de información de terceros. El trabajo es demostrativo y el código es propio.

En un encargo real el target se acuerda con Cobranza y Riesgo, se auditan la calidad y los tiempos de disponibilidad de los datos, se revisan sesgos y regulación, se monitorea estabilidad y calibración, y los datos del cliente no se comparten ni se publican.

Contacto: contacto@quorumrisk.co, quorumrisk.co
