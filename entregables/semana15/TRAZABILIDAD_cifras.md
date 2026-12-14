# Trazabilidad de las cifras del informe de latencia (semana 15)

Cada cifra del informe sale de un archivo de `latencia/resultados/` (o de la fuente indicada). Las rutas son claves del JSON.
Revisado el 14-12-2026 después de la segunda auditoría.

| Cifra o afirmación del informe | Fuente |
|---|---|
| Lo que pide la clase: entregable, protocolo de perfilado, SLO de ejemplo (p95 < 150 ms, error < 0.5 %), presupuesto de latencia, definición de la línea de base y plantilla de 2 a 3 páginas | Presentación `Maestria2_IA12.pptx` del Dr. Glen Rodríguez (Google Drive del curso), leída en el original el 14-12-2026 |
| Largo del corpus: mediana 9 932, 70 000 epicrisis, máximo 58 156 | `reportes/eda_resumen.json` → `descriptivas.largo_caracteres` |
| Mediana de 1 515 palabras en el corpus | `reportes/eda_resumen.json` (palabras por epicrisis) |
| Juego largo de etapas: mediana 9 877 caracteres, 1 486 palabras, p95 20 228; juego corto: 1 000 caracteres | `etapas.json` → `juegos.<juego>.largo_caracteres` (`p50`, `p95`), `palabras_p50` |
| Los juegos se reproducen con el `comun.py` actual | Regenerados el 14-12: etapas largo 9 877 / 20 228 / 36 995, corto 1 000, lotes 10 589, iguales a los JSON |
| Detección de una historia larga: 26.7 ms (optimizaciones, 10:31) y 35.8 ms (etapas, 09:37) | `optimizaciones.json` → `juegos.largo.assume_finite.sin_ms.p50` y `entorno.fecha`; `etapas.json` → `juegos.largo` (solo detección, p50) y `entorno.fecha` |
| Tabla 1, Figura 1 y Tabla A4 | `carga_resumen.json` (lo arma `latencia.resumen_carga` con `carga_rep1.json`, `carga_rep2.json` y `carga_rep3.json`): `p50_ms`, `p95_ms`, `rendimiento_rps`, `errores_pct`, `cpu_nucleos_p50`, `memoria_mb_p50` (mediana, mínimo y máximo de las tres) |
| p99 a 10/s: 51.4 (1 proceso) y 54.5 (4 procesos) | mediana de `pruebas[i].escalones.10.latencia_censurada_ms.p99` de los tres `carga_rep*.json` (51.9, 51.4, 43.7 y 46.8, 54.5, 55.6) |
| Picos de memoria 220 y 855 MiB | máximo de `memoria_mb_max` en los tres `carga_rep*.json` (220.4 y 854.9); la memoria se calcula en MiB (`rss / 2**20`, `carga.py`) |
| “15 en las tres repeticiones” (1 proceso) | `carga_rep1.json` → `pruebas[0].escalones.20.latencia_censurada_ms.p95` = 375.3 (mayor que 150) |
| “75 en la mediana y en las tres repeticiones” (4 procesos) | p95 a 75/s: 79.2, 132.7 y 81.0; a 100/s: 491.7 a 1 000.0; errores 0 |
| 1 proceso desde 50/s: 23 a 27 atendidas por segundo, 30 % a 69 % de errores | `rendimiento_rps` 23.18 a 26.9 y `tasa_errores_pct` 30.2 a 68.95 en los tres `carga_rep*.json` |
| 4 procesos: p95 por debajo de 60 ms hasta 50/s en las tres repeticiones | máximo de `latencia_censurada_ms.p95` de 10 a 50/s con 4 procesos: 56.3 (repetición 3, 15/s) |
| Largo de la prueba de carga: mediana 10 045 caracteres | `carga_rep1.json` → `largo_caracteres.p50` |
| Reparto de errores con 1 proceso: 620 de 999, 1 780 de 2 377 y 3 362 de 4 021 | `carga_resumen.json` → `configuraciones.1.<tasa>.estados_error` (suma de las tres repeticiones) |
| Núcleos máximos: 1.2 (1 proceso) y 4.3 (4 procesos); 97.8 / 30.0 = 3.3 | `cpu_nucleos_max` de los tres `carga_rep*.json` (1.19 y 4.27) |
| CPU del cliente: mediana 0.03 a 0.12, picos de 2.6 | `carga_resumen.json` → `cpu_cliente_nucleos_p50.mediana` y `cpu_cliente_nucleos_max` (2.56) |
| Límite de 1 GiB del contenedor | `prototipo/compose.vps.yml` (`mem_limit: 1g`, que Docker interpreta en GiB) |
| Tabla 2 (8.5, 27.7, 7.8 ms; 19, 63, 18 %; suma 44.0) | suma de las etapas p50 de `etapas.json` → `juegos.largo.etapas_ms`, según la agrupación de la tabla |
| Bloque C 12.2 y 11.9 ms; tabla 5.3 ms; 17.5 ms = 40 % | `etapas.json` → `etapas_ms.bloque_C_dominio.p50`, `etapas_ms.tabla.p50`; 12.151 + 5.340 = 17.491; 17.491 / 44.049 = 39.7 % |
| El tiempo del bloque C de la prueba por etapas incluye seleccionar sus columnas | `latencia/medir_etapas.py`, línea 66 (`transform(tabla[cols_c])` dentro del cronómetro) |
| Bloque C medido aparte: 7.1 ms por llamada | `perfil_bloque_c.txt` → “bloque C completo: 7.112”, columnas seleccionadas antes (`perfil_bloque_c.py`, línea 29) |
| Regresión logística 0.2 ms | `etapas.json` → `juegos.largo.etapas_ms.clasificador.p50` (0.223) |
| Tabla 3, micro-lotes (38.3 → 19.0 y 15.8; −50 % y −59 %) e igualdad con 128 historias | `lotes.json` → `tamanos.<n>.por_historia_ms.p50`; `optimizaciones.json` → `juegos.<juego>.micro_lotes_igualdad` |
| Tabla 3 y A.8, texto compartido (23.2 → 21.5 → 16.5 ms; −7 %, −23 %, −29 %; cortas 12.7 → 11.3, −11 %) | `optimizaciones.json` → `juegos.<juego>.texto_compartido`; (12.673 − 11.342) / 12.673 = 10.5 % |
| Tabla 3, `assume_finite` (26.7 → 25.5 ms, −4 %; control 26.7) | `optimizaciones.json` → `juegos.largo.assume_finite` (`sin_ms`, `con_ms`, `sin_control_ms`) |
| Precarga: 0.74 s en un proceso nuevo; 52 ms con scikit-learn ya importado | `arranque.json` → `cargar_modelo_ms.p50` (739); `etapas.json` → `carga_modelo_ms` (52.3, una medición) |
| 1 060 historias en la comprobación de igualdad | `optimizaciones.json` → 2 juegos × (`n` 500 + `calentamiento` 30) |
| Sprint 3 terminó con A+B+C; los sprints 4 y 5 no lo reemplazaron | README de `origin/sprint3-hiperparametros-pruning` (fda6828; se mantiene D2 con A+B+C para la HE1 y la revisión ciega); README de `origin/sprint4-semana11-mejora-modelo` y de `origin/sprint5-logistica-vs-linearsvc` (“Ningún LinearSVC cumple la regla… Se mantiene la regresión logística”) |
| Tabla 4, calidad (0.8667 ± 0.0035 y 0.8732 ± 0.0025; 0.8506 ± 0.0017 y 0.8562 ± 0.0021; 0.0065 ± 0.0017) | `reportes/fe_resultados.json` → `cv.A`, `cv.A+B+C` (`pr_auc`, `roc_auc`, `dif_pr_auc_vs_A`) |
| 5 de 5 *folds* | `reportes/fe_folds.csv` → `pr_auc` de A+B+C mayor que el de A en los folds 1 a 5 |
| Tabla 4, atributos con MIMIC-IV (20 000 y 40 092) y predicción por fold (40.6 ± 18.3 y 31.7 ± 2.3 s) | `reportes/fe_resultados.json` → `cv.<config>.n_atributos.media` (40 091.8) y `seg_prediccion` (media y std) |
| Un quinto de 55 915 epicrisis de entrenamiento | `reportes/fe_resultados.json` → `n_train` y `validacion` (StratifiedGroupKFold de 5, solo en train) |
| Tabla 4, tiempos y atributos de la demostración (2.3 y 12.0; 3.9 y 17.6; 539 y 1 963) | `baseline.json` → `juegos.largo.A_ms`, `juegos.largo.A+B+C_ms`, `atributos` |
| Vocabulario del modelo de demostración: 539 (A) y 1 383 (B) | `len(vocabulary_)` de los vectorizadores del modelo medido (`latencia/_modelos`); 539 + 1 383 + 41 columnas del bloque C = 1 963 |
| HE1: 0.0853 (0.8706 frente a 0.7853), IC 95 % por paciente 0.0785 a 0.0923 | `logs/metrics_he1.txt` de la rama `origin/he1-contraste` (semilla 42, sin etiqueta dudosa; IC por percentiles, 2 000 remuestreos de pacientes pareados) |
| Tabla A2, Figura A1 y etapas del texto (6.6 y 18.5 ms; Id. de Evento 8.7 ms) | `etapas.json` → `juegos.<juego>.total_ms` y `etapas_ms` |
| El Id. de Evento aplica sus propios vectorizadores | estructura del modelo del Anexo 02 (`anexo02.pipe.named_steps["texto"].transformer_list`, palabras y bigramas) |
| Perfil del bloque C (cerca de 40 % y 20 %) | `perfil_bloque_c.txt` (`check_array`, `_validate_input`, `_safe_indexing`) |
| Tabla A3 (2 292 / 2 367; 739 / 790; 31.9 / 40.9; 28.6 / 50.4; 179) y 31 MiB | `arranque.json` → `importar_ms`, `cargar_modelo_ms`, `primera_deteccion_ms`, `deteccion_6_a_26_ms` (p50 y max), `memoria_mb.rss_modelo_mb`; 178.7 − 148.1 |
| Tabla A5 (micro-lotes) y Figura A2; 3 lotes de calentamiento | `lotes.json` → `tamanos.<n>`, `calentamiento` |
| Tabla A6 | `carga_rep1.json` → `robustez.mezcla_20rps.<tipo>.latencia_ms`, `robustez.casos_limite` (mediana de tres) |
| Topes de 20 000 caracteres, 100 000 caracteres, 50 MB y 2 MB | `prototipo/app.py` (`max_chars=20000` en modo servidor), `prototipo/interoperabilidad.py` (`LARGO_MAX_TEXTO`), `prototipo/.streamlit/config.toml` (`maxUploadSize = 50`), `prototipo/compose.vps.yml` (`STREAMLIT_SERVER_MAX_UPLOAD_SIZE: "2"`) |
| A.7, corridas preliminares (1 proceso saturado desde 25; 4 procesos 74.8 por segundo con p95 261 ms; 1 proceso 29.5 con p95 434 ms; 4 procesos 64 con p95 4.2 s y 6.3 % de errores a 100) | `carga_preliminar_1.json` → `pruebas[0].escalones.25`, `pruebas[1].escalones.75`; `carga_preliminar_2.json` → `pruebas[0].escalones.30`, `pruebas[1].escalones.75` y `.100` |
| Entorno: i5-11400H, 6 núcleos y 12 hilos, 15.6 GiB, Windows 11, enchufado, Python 3.13.9, scikit-learn 1.7.2, NumPy 2.3.5, pandas 2.3.3 | `entorno` de cualquier JSON de resultados (`ram_gb` = total / 2**30) |
| Anaconda; FastAPI 0.141.1, uvicorn 0.52.1, aiohttp 3.13.2, psutil 7.0.0 | `sys.version` (“packaged by Anaconda, Inc.”) y `__version__` de cada paquete, consultados el 14-12-2026 en el mismo entorno |
| Imagen `python:3.13-slim`; versiones fijadas | `prototipo/Dockerfile` (`FROM python:3.13-slim`); `prototipo/requirements.txt` (pandas 2.3.3, numpy 2.3.5, scikit-learn 1.7.2) |
| ONNX | onnx/sklearn-onnx, *commit* `c18ed380fa`, `skl2onnx/operator_converters/`: `text_vectoriser.py` (rechaza `strip_accents`; cambia el patrón por defecto por `[a-zA-Z0-9_]+`), `function_transformer.py` (rechaza `func`), `one_hot_encoder.py` (categorías poco frecuentes solo con columnas por separado), `imputer_op.py` (texto con faltante no textual; sin `add_indicator`). Configuración del modelo leída del `.joblib` medido: `strip_accents='unicode'`, patrón por defecto, `log1p`, `add_indicator=True` en conteos y edad, NaN en el imputador categórico, categorías poco frecuentes en `servicio` y `servicio_alta` |
| GPU | scikit-learn 1.7.2, `doc/faq.rst` (“Will you add GPU support?”) y `doc/modules/array_api.rst` (lista de estimadores); GPU de la computadora en `entorno.gpu_no_usada` de los `carga_rep*.json` |
