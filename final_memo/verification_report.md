# Verificación final de resultados — Hospital Emergency Demand Forecasting in Castilla y León

**Alcance y método.** Auditoría de lectura de los datos brutos y procesados, los notebooks 00–11, seis pipelines guardados, predicciones, métricas y documentos de WP1, WP2 y WP3. Se ejecutó [`scripts/verify_artifacts.py`](scripts/verify_artifacts.py), que cuenta los CSV brutos por registros, reconstruye etiquetas y features, recalcula matrices desde las predicciones y ejecuta **solo inferencia** con el Random Forest guardado. Los resultados detallados están en [`annexes/audit_checks.json`](annexes/audit_checks.json). No se entrenó, seleccionó ni reajustó un modelo o threshold con 2025.

## 1. Datos, población y particiones

| Comprobación | Resultado | Evidencia original |
|---|---:|---|
| Registros de urgencias 2022–2023 | 2.105.373 | `data/raw/urgencias_2022_2023.csv`; notebook `02_data_preparation.ipynb`, celdas 4–6 |
| Registros de urgencias 2024–2025 | 2.237.281 | `data/raw/urgencias_2024_2025.csv`; notebook 02, celdas 4–6 |
| Total original | **4.342.654** | Los dos CSV anteriores; suma independiente de `daily_visits` en `data/processed/hospital_daily_2022_2025.csv`; WP1 report, pp. 2 y 5 |
| Hospitales | **14** | `hospital_daily_2022_2025.csv`; notebook 02, celdas 13–15 |
| Hospital-days 2022–2025 | **20.454** | `hospital_daily_2022_2025.csv` e `integration/hospital_environmental_daily_2022_2025.csv`; notebook 05, celdas 48–50 |
| Cobertura | 14 series completas de 1.461 fechas, 2022-01-01 a 2025-12-31, sin duplicados hospital-fecha | `hospital_daily_2022_2025.csv`; notebook 07, celda 2 |

La suma de visitas diarias iguala exactamente el número de registros brutos. La tabla [`tables/dataset_summary.csv`](tables/dataset_summary.csv) recoge fechas, visitas, hospital-days y positivos con su procedencia. **Visitas** en dicha tabla son registros de asistencia agregados por periodo; **hospital-days** son filas de modelado.

| Periodo | Fechas inclusivas | Hospital-days | High-demand | Evidencia |
|---|---|---:|---:|---|
| Training/fitting | 2022-01-01 a 2023-12-31 | 10.220 | 1.001 | `modeling/history_train.csv`, notebook 07, celdas 4 y 13 |
| Hyperparameter tuning | 2024-01-01 a 2024-06-30 | 2.548 | 374 | `modeling/training/hyperparameter_search.csv`, notebook 08, celda 10 |
| Model y threshold selection | 2024-07-01 a 2024-12-31 | 2.576 | 468 | `modeling/training/validation_results.csv`, notebook 08, celdas 12–14 |
| Validation total | 2024-01-01 a 2024-12-31 | 5.124 | 842 | `modeling/history_validation.csv`, notebook 07, celda 13 |
| Test independiente | 2025-01-01 a 2025-12-31 | **5.110** | **1.211** | `modeling/history_test.csv`, `modeling/evaluation/test_predictions.csv`, notebook 09, celdas 3–4 |

Las dos mitades de 2024 suman la validación completa; sus cifras no deben presentarse como una única estimación de selección. La prueba 2025 contiene los mismos 14 hospitales y 365 fechas por hospital. Los CSV History y Environmental tienen las mismas claves y etiquetas. Los artefactos `reproducibility_metadata.json` y `selected_model.json` documentan el orden cronológico; los hashes de entrada comprobables coinciden con los archivos actuales.

## 2. Target P90 y prevención de leakage

**Regla exacta verificada:** para cada hospital, `historical_p90 = quantile(0.90)` de `daily_visits` **solo de 2022–2023**; `high_demand = 1[daily_visits > historical_p90]`. Los 14 valores recalculados coinciden exactamente con `data/processed/modeling/hospital_thresholds.csv` y `data/processed/baseline/hospital_thresholds.csv`. El mismo P90 se adjunta a train, validation y test. El P90 no aparece entre los predictores. Evidencia: notebooks `04_baseline_analysis.ipynb` celda 8 y `07_feature_engineering.ipynb` celdas 4, 10 y 13; `modeling/feature_metadata.json`; WP1 report p. 7.

**Disponibilidad de features.** Notebook 07, celda 6, usa `shift(2, 3, 7, 14, 28)` por hospital. Las medias móviles de 7 y 28 días usan `shift(2).rolling(window, min_periods=window)`, por lo que acaban en **t−2** y empiezan en t−8 / t−29. Se reconstruyeron sus valores y flags desde la serie diaria completa, incluidas las fronteras entre años; coincidieron con los CSV exportados. Los campos de calendario e identidad son conocidos antes de t. `daily_visits` del día objetivo, triage y edad diaria están excluidos. Los valores ausentes reciben mediana calculada en training y flag fijo; notebook 08, celda 5, restituye `NaN` antes de ajustar los imputadores del pipeline. No se observó leakage directo del outcome de 2025 hacia estas features ni hacia el ajuste guardado.

**Salvedades importantes.** (a) El P90 de training usa el conjunto completo de 2022–2023 y por tanto las etiquetas de comienzos de 2022 son retrospectivas. Las ventanas internas de 2023 en notebook 08 son diagnósticas, no evidencia válida para tuning prospectivo; el propio notebook las excluye de la selección. (b) La fecha de medición ambiental es t−2 cuando existe, pero **fecha de medición no equivale a fecha de publicación**. WP2 report p. 2 y p. 25 reconoce retrasos de hasta 10 días; no hay timestamps de publicación ni prueba de disponibilidad a las 00:00 de t−1. (c) La selección de estación fue provisional y utilizó cobertura de varios años, según `feature_metadata.json` y notebook 05. Esto puede contaminar una comparación retrospectiva de candidatos Environmental; la elección final History no utiliza contaminantes. (d) La disponibilidad de visitas t−2 a las 00:00 de t−1 tampoco está certificada; WP2 propone batch D−1 a las **00:30**, sujeto a disponibilidad de origen (WP2 report p. 2). Se necesita trazabilidad horaria real antes de afirmar un horizonte operativo de al menos 24 horas.

## 3. Inventario de predictores y modelos candidatos

| Configuración | Variables base | Columnas exportadas tras flags | Columnas tras `ColumnTransformer` guardado | Fuente |
|---|---:|---:|---:|---|
| History | **30** = 14 identidad + 9 calendario + 7 visitas históricas | **37** = 30 + 7 flags | **54** | `modeling/feature_metadata.json`; `modeling/history_*.csv`; `training/models/history__random_forest.joblib`; notebooks 07 celdas 10–13 y 08 celda 5 |
| Environmental | **32** = History + NO₂ y PM10 | **41** = 32 + 9 flags | **58** | `modeling/feature_metadata.json`; `modeling/environmental_*.csv`; `training/models/environmental__random_forest.joblib`; notebooks 07 y 08 |

El one-hot del pipeline expande día de semana a 7 columnas y mes a 12; el número **37/41** de WP3 corresponde a predictores exportados, no a variables base ni a dimensiones del pipeline. [`tables/feature_inventory.csv`](tables/feature_inventory.csv) identifica cada columna, familia, fecha máxima del dato y caveat. En el panel completo faltan 1.725 mediciones NO₂ y 2.008 PM10 de t−2 (`integration/hospital_environmental_daily_2022_2025.csv`, notebook 07, celda 8).

Se compararon **6 pipelines** (History/Environmental × Logistic Regression/Random Forest/Gradient Boosting) y **12 opciones de hiperparámetros** (2 por pipeline). `training/hyperparameter_search.csv` contiene las 12 PR-AUC de tuning 2024 H1; `training/validation_results.csv` contiene las métricas de los seis mejores ajustes en las **mismas 2.576 filas de 2024 H2**, con un threshold elegido por pipeline. [`tables/model_candidate_metrics.csv`](tables/model_candidate_metrics.csv) conserva todas las opciones y deja en blanco las métricas H2 de las opciones no seleccionadas; no se han inventado puntuaciones. Notebook 08, celdas 10, 12 y 14, es la fuente del procedimiento. Los seis pipelines `.joblib` y sus preprocessors están en `data/processed/modeling/training/models/`.

La regla primaria de selección fue minimizar `4 × FN + FP` en 2024 H2 entre thresholds 0.10–0.90 (pasos de 0.05) con `alert_rate <= 0.35`. El mínimo del CSV `threshold_search.csv` es **History Random Forest, threshold 0.55, coste 989, alert rate 32.30%**. `selected_model.json` congela modelo, parámetros (100 árboles, profundidad 8, hoja mínima 10), regla y threshold. La razón 4:1 y el 35% son **supuestos hipotéticos**, no costes ni capacidad medidos. El modelo usa `predicted_probability >= 0.55` (notebooks 08 celda 12 y 09 celda 6); el target y Lag-2 usan `> P90`. Ningún score guardado es exactamente 0.55, por lo que cambiar `>=` por `>` no alteraría estas filas concretas, aunque sí cambia la especificación de inferencia.

## 4. Resultados congelados y baselines en 2025

Se recalcularon las cuatro matrices de confusión a partir de `modeling/evaluation/test_predictions.csv` y `baseline/test_predictions.csv` y se verificó su coincidencia con `modeling/evaluation/baseline_comparison.csv` y `baseline/baseline_results.csv`. Todas usan **las mismas 5.110 claves hospital-fecha de 2025**, las mismas 1.211 etiquetas y el mismo P90. Lag-2 no tiene lags ausentes en test. Fuente de las reglas: notebook 04, celdas 10, 14 y 16; comparación: notebook 09, celdas 4, 6 y 12.

| Estrategia | TP | FN | FP | TN | Recall | Precision | Alert rate | Error 4:1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest History, ≥0.55 | **493** | **718** | **509** | **3.390** | **40,71%** | **49,20%** | **19,61%** | **3.381** |
| Always Alert | 1.211 | 0 | 3.899 | 0 | 100,00% | 23,70% | 100,00% | 3.899 |
| Monday Alert | 345 | 866 | 383 | 3.516 | 28,49% | 47,39% | 14,25% | 3.847 |
| Historical Demand (Lag-2) | 394 | 817 | 821 | 3.078 | 32,54% | 32,43% | 23,78% | 4.089 |

[`tables/baseline_metrics.csv`](tables/baseline_metrics.csv) contiene los valores completos y la fuente de cada predicción. El pipeline guardado reproduce las 5.110 probabilidades exportadas con diferencia máxima inferior a `5e−16` (redondeo numérico). La PR-AUC independiente es **0,473993** y ROC-AUC **0,723608** (`test_predictions.csv`, `final_test_metrics.csv`, notebook 09); no se han calculado AUC para reglas binarias sin probabilidad.

El recall **73,29%** y PR-AUC **0,495661 ≈ 0,496** corresponden a **2024 H2**: TP 343 / (343 + FN 125), 2.576 filas (`training/validation_results.csv`, `selected_model.json`, notebook 08). El recall 2025 40,71% corresponde al año completo y a prevalencia 23,70% frente a 18,17% en 2024 H2. La diferencia es descriptiva; los periodos no son idénticos y la cifra H2 se optimizó durante selección. Las seis alternativas sí se compararon dentro del mismo 2024 H2. Las cuatro estrategias finales sí se compararon dentro del mismo 2025. El baseline WP1 de validación **anual** (`baseline/baseline_results.csv`, 5.124 filas) no es comparable directamente con la tabla de candidatos H2.

El intervalo de recall **95% [32,77%, 53,12%]** coincide con `modeling/evaluation/confidence_intervals.csv` (0,32770697–0,53117625); notebook 09, celda 18, usa 1.000 réplicas bootstrap de bloques de 14 fechas por trimestre. Es incertidumbre retrospectiva condicional a 2025, no garantía futura. `4 × 718 + 509 = 3.381`; frente a Lag-2, `(4.089 − 3.381)/4.089 = 17,3147%`, redondeado **17,3%**. Fuente: `modeling/business/cost_sensitivity.csv`, `cost_differences.csv`, notebook 11, celda 6. Son unidades hipotéticas de error, no euros, ahorro realizado ni beneficio clínico. Always Alert viola el límite hipotético de 35% y se mantiene solo como referencia matemática.

## 5. Contraste de las cifras solicitadas

**Confirmadas** por reconstrucción o artefactos originales: 14 hospitales; 4,34 millones (=4.342.654) de registros; 20.454 hospital-days; 5.110 test; 1.211 positivos test; TP 493, FN 718, FP 509, TN 3.390; recall 40,71%; precision 49,20%; alert rate 19,61%; validation recall 73,29% y PR-AUC 0,496; CI de recall [32,77%, 53,12%]; error ponderado 3.381; reducción de 17,3% frente a Lag-2. Las fuentes y cálculos están en las secciones anteriores y en `annexes/audit_checks.json`.

**Discrepancia documental:** `docs/WP3/WP3-Presentation.pdf`, p. 6, afirma **73,39%** de recall en validación. `training/validation_results.csv`, `selected_model.json`, `docs/WP3/WP3-Report.md` y los conteos 343/468 dan **73,29%**. Corregir la diapositiva a 73,29% en una revisión editorial; no modificar predicciones ni modelo.

**Tensión documental:** WP2 report p. 8 usa formulaciones en presente para una infraestructura “deployed”, pero el mismo documento p. 4 la presenta como **proposed infrastructure** y da objetivos estimados. El repositorio contiene notebooks, CSV, figuras y modelos serializados; **no** contiene DAGs de Airflow, configuración MinIO/PostgreSQL, servicio de scoring programado, dashboard/API, logs de alertas u observaciones prospectivas. Por ello, clasificar la arquitectura como **propuesta no verificable como despliegue** en el memo. Solicitar evidencia operativa separada si se quiere afirmar implementación.

**Dato no disponible:** timestamps reales de llegada y publicación de feeds, completitud de t−2 antes de las 00:00, costes de alertas y omisiones, capacidad validada por Sacyl, respuestas del personal, outcomes clínicos, métricas prospectivas y benchmarking de inferencia/servicio en producción. WP2 report p. 4 comunica una prueba local de parsing histórico (~8 s), que no equivale a benchmark end-to-end. Resolver mediante trazas de fuente y shadow mode prospectivo, con criterios acordados antes de un piloto.

## 6. Estado real de implementación

**Implementado retrospectivamente en el repositorio:** subsetting y preparación (notebooks 00–03), reglas y predicciones baselines WP1 (04), integración ambiental provisional y análisis (05–06), features y P90 (07), tuning/selección y modelos serializados (08), inferencia y evaluación 2025 con bootstrap (09), explicabilidad retrospectiva (10), sensibilidad de errores y evaluación de readiness (11). Fuente adicional: `data/processed/`, `figures/`, `docs/WP3/WP3-Report.md`.

**Propuesto o sin prueba de operación:** ingesta autorizada automática HIS/HCIS, Airflow, MinIO, PostgreSQL Silver/Gold y fact_alert, dashboard/API, auditoría de decisiones humanas, seguridad/monitorización en producción, shadow mode, piloto y despliegue; WP2 report pp. 4, 7–10, 18 y 24–27; notebook 11 `deployment_readiness.csv`. Los gráficos de SHAP/permutación existentes explican asociaciones de las predicciones de 2025, no prueban causalidad ni utilidad clínica.

## 7. Resolución recomendada de los problemas detectados

1. Corregir el 73,39% de la presentación WP3 a **73,29%**, citando `validation_results.csv` y 343/468.
2. Especificar junto a cada métrica el periodo exacto (2024 H1 tuning, 2024 H2 selección o 2025 test) y el estado de selección; evitar comparar 2024 anual con H2 como si fuesen las mismas filas.
3. Certificar mediante timestamps la llegada de visitas t−2, el cálculo y la emisión de la alerta. Si el batch empieza a las 00:30 de t−1, revisar la hora prometida y validar de nuevo el horizonte operacional **en un nuevo ciclo**.
4. Antes de usar Environmental en producción, verificar latencia de publicación y fijar la asignación estación-hospital usando solo información disponible al desarrollar el modelo.
5. Validar con Sacyl el coste 4:1, el 35% de capacidad, el outcome y los criterios por hospital. Evaluar nuevos desarrollos con un nuevo holdout o prospectivamente; **no reajustar** el modelo o threshold congelados usando el test 2025.

## 8. Ampliación para el Executive Memo: EDA y WP2

Las nuevas figuras [`figures/eda_executive_summary.png`](figures/eda_executive_summary.png) y sus CSV usan el P90 **congelado en 2022–2023**. En 2022–2025 la prevalencia es **32,23% los lunes** y **4,41% los sábados**. Las cifras **24,03%** y **2,77%** de `data/processed/eda/high_demand_weekday.csv` proceden de un P90 descriptivo ajustado con los cuatro años (notebook 03, celdas 18–19); no representan el target del modelo. Training es **9,79%** y 2025 **23,70%** con el P90 congelado. La reconciliación y los originales copiados para Annex A están en [`annexes/eda_summary.md`](annexes/eda_summary.md).

La ampliación de ingeniería está en [`annexes/engineering_summary.md`](annexes/engineering_summary.md), con volúmenes y calidad recalculados, procedencia de los esquemas, [`annexes/data_dictionary.csv`](annexes/data_dictionary.csv) y diagramas. WP2 define por separado `fact_hospital_day`, `hospital_environment_day`, `fact_alert` y `alert_status_history`, pero el repositorio solo demuestra artefactos retrospectivos en CSV. No se hallaron tablas PostgreSQL materializadas, DDL, DAGs ni registros de alertas operativas.

