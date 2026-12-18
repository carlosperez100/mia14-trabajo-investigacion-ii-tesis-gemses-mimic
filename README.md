<p align="left"><img src="docs/sprint1/logo_uni.png" alt="Universidad Nacional de Ingeniería" height="70"></p>

# Detección de eventos adversos en epicrisis (MIMIC-IV) para su priorización con el Modelo GEMSES

Proyecto de investigación de la Maestría en Inteligencia Artificial de la UNI. Curso MIA-14 Trabajo de Investigación II, ciclo 2026-2, sección B.

- Autor: Carlos Pérez Pérez ([@carlosperez100](https://github.com/carlosperez100)).
- Docente: Dr. Ing. Glen Dario Rodríguez Rafael ([@GlenRodriguez](https://github.com/GlenRodriguez)).

Este README es el índice único del código del curso. La rama `sprint5-semana14-codigo-integrado` reúne en un solo lugar el trabajo de todas las ramas entregadas, desde la semana 2 hasta la semana 14. Para cada entregable se indica dónde está el código, dónde se ejecutó y dónde queda la evidencia de la corrida. Las ramas originales se conservan sin cambios, porque son las que se entregaron.

---

## 1. Dónde se ejecutó el código

Como se aprecia en la Tabla 1, el código corrió en dos equipos. Todo lo que usa MIMIC-IV se ejecutó en una computadora personal. El servidor de demostración solo ejecutó el prototipo con el modelo de demostración y la medición de latencia.

Tabla 1. Equipos en los que se ejecutó el código

| Equipo | Características | Qué se ejecutó | Evidencia |
|---|---|---|---|
| Computadora personal | Windows 11, Intel Core i5-11400H (6 núcleos, 12 hilos), 15.6 GiB de RAM, Python 3.13.9. Tiene una GPU NVIDIA GeForce GTX 1650, que no se usó. Todo corrió en CPU | Todas las corridas con MIMIC-IV, de la semana 3 a la semana 13, y el contraste de la HE1. También los 12 cuadernos, las 89 pruebas del prototipo y la medición de latencia local con el modelo de demostración | [`logs/`](logs/), con un registro por corrida y su fecha y hora en el nombre; campo `entorno` de [`latencia/resultados/etapas.json`](latencia/resultados/etapas.json) |
| Servidor de demostración | Linux, AMD EPYC 9354P, 2 núcleos, 7.8 GiB de RAM. El contenedor se limitó a 1.5 núcleos y 1 GiB. Python 3.13.18 | El prototipo con el modelo de demostración, entrenado con historias clínicas inventadas, y la medición de latencia del 14-12-2026, que corrió en un contenedor aparte con un servicio mínimo. No se usó ningún dato de MIMIC-IV | [`latencia/resultados/servidor/`](latencia/resultados/servidor/), campo `entorno` de [`etapas.json`](latencia/resultados/servidor/etapas.json) |

Fuente: elaboración propia a partir de los campos `entorno` de los dos archivos `etapas.json` y de [`latencia/resultados/baseline.json`](latencia/resultados/baseline.json), y de los metadatos de los cuadernos.

Los datos de MIMIC-IV no están en el repositorio, porque el acuerdo de uso de PhysioNet no permite redistribuirlos. El código los lee desde las carpetas que se fijan en el archivo `.env` (`MIMIC_DIR`, `MIMIC_NOTE_DIR` y `ETIQUETAS_DIR`). En [`data/bitacora_datos.csv`](data/bitacora_datos.csv) queda la huella SHA-256 de las epicrisis, de los diagnósticos y de las tablas de etiquetas. Las huellas de las demás tablas que lee el EDA están en [`reportes/eda_resumen.json`](reportes/eda_resumen.json).

### Cómo se reconoce que el código corrió

Cada programa de experimentos de [`src/`](src/) escribe al empezar un registro en [`logs/`](logs/), con la fecha y la hora en el nombre. El registro guarda la configuración usada y los resultados de la corrida. Los registros que llevan `_prueba_` en el nombre son corridas cortas de control.

Los resultados de cada corrida quedan en [`reportes/`](reportes/) como archivos JSON y CSV, y las figuras en [`reportes/figuras/`](reportes/figuras/).

Los 12 cuadernos de [`notebooks/`](notebooks/) están ejecutados. Todas sus celdas de código tienen número de ejecución y salida guardada. Por ello, GitHub los muestra sin volver a correrlos.

Las 89 pruebas del prototipo se ejecutaron en esta rama el 18-12-2026 y pasan (`python -m pytest tests`).

---

## 2. Índice por entregable

Los entregables siguen el orden y las fechas de Teachlr. En cada uno se indica la rama en la que se entregó, que conserva su README con la explicación completa de esa semana.

### Semana 2 (25-09-2026). Diseño reproducible del flujo experimental

- Documento: [`entregables/semana2/Entregable_Semana2_Pipeline_Reproducible_CarlosPerez.pdf`](entregables/semana2/Entregable_Semana2_Pipeline_Reproducible_CarlosPerez.pdf).
- Rama original: [`main`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/main).

### Semana 3 (02-10-2026). Repositorio con su README y la primera corrida del *pipeline*

- Código: [`src/run_pipeline.py`](src/run_pipeline.py), [`src/ingesta.py`](src/ingesta.py), [`src/preprocesado.py`](src/preprocesado.py), [`src/baseline.py`](src/baseline.py), [`src/reporte_baseline.py`](src/reporte_baseline.py) y [`src/utils.py`](src/utils.py).
- Configuración: [`config/config.yaml`](config/config.yaml).
- Cuaderno ejecutado: [`notebooks/01_EDA_sprint1.ipynb`](notebooks/01_EDA_sprint1.ipynb).
- Corridas: [`logs/ingesta_20260930_170447.log`](logs/ingesta_20260930_170447.log), [`logs/preprocesado_20260930_170515.log`](logs/preprocesado_20260930_170515.log), [`logs/baseline_20260930_170652.log`](logs/baseline_20260930_170652.log) y [`logs/ingesta_20261002_175553.log`](logs/ingesta_20261002_175553.log).
- Resultados: [`logs/metrics_baseline.txt`](logs/metrics_baseline.txt), [`reportes/ingesta_resumen.json`](reportes/ingesta_resumen.json), [`reportes/preprocesado_resumen.json`](reportes/preprocesado_resumen.json) y [`reportes/baseline_resultados.json`](reportes/baseline_resultados.json).
- Otros: matriz de consistencia en [`entregables/semana3/`](entregables/semana3/), subida el 08-10-2026, plan del *sprint* en [`entregables/sprint1/`](entregables/sprint1/) y [presentación del *Sprint* 1](https://carlosperez100.github.io/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/sprint1/).
- Rama original: [`main`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/main).

### Semana 4 (09-10-2026). Análisis exploratorio de datos (EDA)

- Código: [`src/eda.py`](src/eda.py), [`src/eda_variables.py`](src/eda_variables.py) y [`src/eda_texto.py`](src/eda_texto.py).
- Cuaderno ejecutado: [`notebooks/02_EDA_semana4.ipynb`](notebooks/02_EDA_semana4.ipynb), secciones 1 a 6.
- Corridas: [`logs/eda_20261008_203213.log`](logs/eda_20261008_203213.log) a [`logs/eda_20261016_095114.log`](logs/eda_20261016_095114.log), ocho en total, del 08-10-2026 al 16-10-2026.
- Resultados: [`logs/metrics_eda.txt`](logs/metrics_eda.txt), [`reportes/eda_resumen.json`](reportes/eda_resumen.json) y [`reportes/eda_eventos_231.csv`](reportes/eda_eventos_231.csv).
- Rama original: [`sprint1-eda`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint1-eda).

### Semana 5 (16-10-2026). *Feature engineering*

- Código: [`src/features.py`](src/features.py), [`src/variables_dominio.py`](src/variables_dominio.py) y [`src/experimentos_fe.py`](src/experimentos_fe.py).
- Cuaderno ejecutado: [`notebooks/02_EDA_semana4.ipynb`](notebooks/02_EDA_semana4.ipynb), sección 7.
- Corrida: [`logs/experimentos_fe_20261015_192534.log`](logs/experimentos_fe_20261015_192534.log).
- Resultados: [`logs/metrics_fe.txt`](logs/metrics_fe.txt), [`reportes/fe_resultados.json`](reportes/fe_resultados.json) y [`reportes/fe_folds.csv`](reportes/fe_folds.csv).
- Rama original: [`sprint2-feature-engineering`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint2-feature-engineering).

### Semana 6 (23-10-2026). Informe de *sprint*: variantes de los datos

- Código: [`src/variantes_datos.py`](src/variantes_datos.py), [`src/experimentos_datos.py`](src/experimentos_datos.py) y [`src/figuras_datos.py`](src/figuras_datos.py).
- Cuaderno ejecutado: [`notebooks/03_sprint2_semana6_variantes_datos.ipynb`](notebooks/03_sprint2_semana6_variantes_datos.ipynb).
- Corrida: [`logs/experimentos_datos_20261022_143435.log`](logs/experimentos_datos_20261022_143435.log).
- Resultados: [`logs/metrics_datos.txt`](logs/metrics_datos.txt), [`reportes/datos_resultados.json`](reportes/datos_resultados.json) y [`reportes/datos_folds.csv`](reportes/datos_folds.csv).
- Rama original: [`sprint2-feature-engineering`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint2-feature-engineering).

### Semana 7 (30-10-2026). Búsqueda de hiperparámetros, importancia de variables y matriz de consistencia

- Código: [`src/experimentos_hp.py`](src/experimentos_hp.py), [`src/figuras_hp.py`](src/figuras_hp.py), [`src/importancia_variables.py`](src/importancia_variables.py), [`src/figuras_imp.py`](src/figuras_imp.py), [`src/experimentos_d3.py`](src/experimentos_d3.py), [`src/negativas_liberadas.py`](src/negativas_liberadas.py) y [`src/perfil_liberadas.py`](src/perfil_liberadas.py).
- Cuadernos ejecutados: [`notebooks/04_sprint3_semana7_hiperparametros.ipynb`](notebooks/04_sprint3_semana7_hiperparametros.ipynb), [`notebooks/05_sprint3_semana7_importancia_variables.ipynb`](notebooks/05_sprint3_semana7_importancia_variables.ipynb) y [`notebooks/06_sprint3_semana7_completo.ipynb`](notebooks/06_sprint3_semana7_completo.ipynb), que reúne toda la semana.
- Corridas: [`logs/experimentos_hp_20261028_081924.log`](logs/experimentos_hp_20261028_081924.log), que armó la caché de conteos, [`logs/experimentos_hp_20261028_084713.log`](logs/experimentos_hp_20261028_084713.log), que hizo la búsqueda, [`logs/importancia_variables_20261028_113131.log`](logs/importancia_variables_20261028_113131.log), [`logs/experimentos_d3_20261029_111253.log`](logs/experimentos_d3_20261029_111253.log) y [`logs/perfil_liberadas_20261029_132145.log`](logs/perfil_liberadas_20261029_132145.log).
- Resultados: [`reportes/hp_resultados.json`](reportes/hp_resultados.json), [`reportes/importancia_resultados.json`](reportes/importancia_resultados.json), [`reportes/importancia_grupos.csv`](reportes/importancia_grupos.csv) y [`reportes/d3_resultados.json`](reportes/d3_resultados.json).
- Matriz de consistencia y operacionalización: [`entregables/semana7/`](entregables/semana7/).
- Ramas originales: [`sprint3-hiperparametros`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint3-hiperparametros), [`sprint3-importancia-variables`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint3-importancia-variables) y [`sprint3-etiqueta-d3`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint3-etiqueta-d3).

### Semana 8 (06-11-2026). Búsqueda con *pruning* y registro de ensayos

- Código: [`src/experimentos_hp_pruning.py`](src/experimentos_hp_pruning.py) y [`src/figuras_hp_pruning.py`](src/figuras_hp_pruning.py).
- Cuaderno ejecutado: [`notebooks/07_sprint3_semana8_hiperparametros_pruning.ipynb`](notebooks/07_sprint3_semana8_hiperparametros_pruning.ipynb).
- Corridas: [`logs/experimentos_hp_pruning_20261102_131402.log`](logs/experimentos_hp_pruning_20261102_131402.log) y [`logs/experimentos_hp_pruning_20261104_133819.log`](logs/experimentos_hp_pruning_20261104_133819.log), porque la corrida se interrumpió y se retomó.
- Registro de ensayos: [`logs/hpo_runs.csv`](logs/hpo_runs.csv).
- Resultados: [`logs/metrics_hp_pruning.txt`](logs/metrics_hp_pruning.txt), [`reportes/hp_pruning_resultados.json`](reportes/hp_pruning_resultados.json) y [`reportes/hp_pruning_ensayos.csv`](reportes/hp_pruning_ensayos.csv).
- Rama original: [`sprint3-hiperparametros-pruning`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint3-hiperparametros-pruning).

### Examen parcial (13-11-2026). Informe parcial y prototipo

- Informe y presentación: [`slides/examen_parcial/`](slides/examen_parcial/).
- Prototipo del sistema: [`prototipo/`](prototipo/), con su explicación en [`prototipo/README.md`](prototipo/README.md).
- Ejecución del prototipo: `streamlit run prototipo/app.py`.
- Pruebas: [`tests/`](tests/).
- Versión: las carpetas `prototipo/` y `tests/` de esta rama tienen la versión del 14-12-2026, con 89 pruebas. La versión del examen, con 39 pruebas, está en la rama `sprint4-prototipo`.
- Ramas originales: [`sprint4-informe-parcial`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint4-informe-parcial) y [`sprint4-prototipo`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint4-prototipo).

### Semana 11 (27-11-2026). Mejora del modelo

- Código: [`src/experimentos_semana11.py`](src/experimentos_semana11.py), con el diseño en [`config/semana11_mejora.yaml`](config/semana11_mejora.yaml).
- Cuaderno ejecutado: [`notebooks/08_sprint4_semana11_mejora_modelo.ipynb`](notebooks/08_sprint4_semana11_mejora_modelo.ipynb).
- Corrida: [`logs/experimentos_semana11_20261126_190948.log`](logs/experimentos_semana11_20261126_190948.log).
- Resultados: [`reportes/semana11_resultados.json`](reportes/semana11_resultados.json) y [`reportes/semana11_folds.csv`](reportes/semana11_folds.csv).
- Rama original: [`sprint4-semana11-mejora-modelo`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint4-semana11-mejora-modelo).

### Semana 12 (04-12-2026). Análisis por subgrupos y matriz de consistencia

- Código: [`src/analisis_subgrupos_semana12.py`](src/analisis_subgrupos_semana12.py), con el diseño en [`config/semana12_subgrupos.yaml`](config/semana12_subgrupos.yaml).
- Cuaderno ejecutado: [`notebooks/09_sprint5_semana12_subgrupos.ipynb`](notebooks/09_sprint5_semana12_subgrupos.ipynb).
- Corrida: [`logs/analisis_subgrupos_semana12_20261204_082934.log`](logs/analisis_subgrupos_semana12_20261204_082934.log).
- Resultados: [`reportes/semana12_resultados.json`](reportes/semana12_resultados.json), [`reportes/semana12_subgrupos.csv`](reportes/semana12_subgrupos.csv) y [`reportes/semana12_folds.csv`](reportes/semana12_folds.csv).
- Matriz de consistencia: [`entregables/semana12/Matriz_consistencia_y_generalizacion_CarlosPerez.pdf`](entregables/semana12/Matriz_consistencia_y_generalizacion_CarlosPerez.pdf).
- Ramas originales: [`sprint5-semana12-subgrupos`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana12-subgrupos) y [`semana12-matriz-consistencia`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/semana12-matriz-consistencia).

### Semana 13 (11-12-2026). *Slicing*, ablación por bloques y otro algoritmo

- Código: [`src/slices_semana13.py`](src/slices_semana13.py), [`src/ablacion_semana13.py`](src/ablacion_semana13.py) y [`src/experimentos_linearsvc.py`](src/experimentos_linearsvc.py).
- Diseños: [`config/semana13_slices.yaml`](config/semana13_slices.yaml), [`config/semana13_adicional.yaml`](config/semana13_adicional.yaml), [`config/semana13_ablacion.yaml`](config/semana13_ablacion.yaml) y [`config/logistica_vs_linearsvc.yaml`](config/logistica_vs_linearsvc.yaml).
- Cuadernos ejecutados: [`notebooks/10_sprint5_semana13_slices.ipynb`](notebooks/10_sprint5_semana13_slices.ipynb) y [`notebooks/11_sprint5_semana13_ablacion.ipynb`](notebooks/11_sprint5_semana13_ablacion.ipynb).
- Corridas: [`logs/slices_semana13_20261204_203735.log`](logs/slices_semana13_20261204_203735.log), [`logs/slices_semana13_adicional_20261204_215935.log`](logs/slices_semana13_adicional_20261204_215935.log), [`logs/experimentos_linearsvc_20261204_215123.log`](logs/experimentos_linearsvc_20261204_215123.log) y [`logs/ablacion_semana13_20261209_193325.log`](logs/ablacion_semana13_20261209_193325.log).
- Resultados: [`reportes/semana13_resultados.json`](reportes/semana13_resultados.json), [`reportes/semana13_slices.csv`](reportes/semana13_slices.csv), [`reportes/semana13_adicional_resultados.json`](reportes/semana13_adicional_resultados.json), [`reportes/semana13_ablacion_resultados.json`](reportes/semana13_ablacion_resultados.json) y [`reportes/linearsvc_resultados.json`](reportes/linearsvc_resultados.json).
- Informe: [`entregables/semana13/Experimentos_sprint_final_CarlosPerez.md`](entregables/semana13/Experimentos_sprint_final_CarlosPerez.md).
- Ramas originales: [`sprint5-semana13-slices`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana13-slices), [`sprint5-semana13-ablacion`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana13-ablacion) y [`sprint5-logistica-vs-linearsvc`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-logistica-vs-linearsvc).

### Semana 14 (18-12-2026). Últimas mejoras del último *sprint*

La carpeta `entregables/semana15/` y la rama `sprint5-semana15-latencia` llevan otro número de semana en el nombre, pero su contenido corresponde a este entregable.

- Cuaderno ejecutado con el código y los resultados: [`notebooks/12_sprint5_semana14_mejoras_latencia.ipynb`](notebooks/12_sprint5_semana14_mejoras_latencia.ipynb). Lee los resultados guardados de las dos máquinas y vuelve a ejecutar las comprobaciones del texto compartido y del largo máximo.
- Latencia: programas en [`latencia/`](latencia/), con su explicación en [`latencia/README.md`](latencia/README.md).
- Informe de latencia: [`entregables/semana15/Informe_latencia_CarlosPerez.md`](entregables/semana15/Informe_latencia_CarlosPerez.md).
- Corridas en la computadora personal: [`latencia/resultados/`](latencia/resultados/), con [`etapas.json`](latencia/resultados/etapas.json), [`carga_resumen.json`](latencia/resultados/carga_resumen.json) y los registros `carga_rep1.log` a `carga_rep3.log`.
- Corridas en el servidor de demostración: [`latencia/resultados/servidor/`](latencia/resultados/servidor/), con [`etapas.json`](latencia/resultados/servidor/etapas.json) y [`carga_resumen.json`](latencia/resultados/servidor/carga_resumen.json).
- Mejoras del prototipo: texto compartido en [`prototipo/texto_compartido.py`](prototipo/texto_compartido.py) y largo máximo de la entrada en [`prototipo/contrato.py`](prototipo/contrato.py), versión 1.2 del contrato.
- Contenedor: [`prototipo/Dockerfile`](prototipo/Dockerfile) y [`prototipo/compose.vps.yml`](prototipo/compose.vps.yml).
- Ramas originales: [`sprint5-semana14-servidor`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana14-servidor), [`sprint5-semana15-latencia`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana15-latencia) y [`sprint5-prototipo-mejoras-latencia`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-prototipo-mejoras-latencia).

### Tesis: prerregistro y contraste de la HE1

- Enmiendas al prerregistro: [`docs/enmienda_1_prerregistro.md`](docs/enmienda_1_prerregistro.md) a [`docs/enmienda_9_prerregistro.md`](docs/enmienda_9_prerregistro.md).
- Huellas de los programas: [`docs/huellas_antes_de_abrir_la_revision_ciega.txt`](docs/huellas_antes_de_abrir_la_revision_ciega.txt) y [`docs/huellas_programas_posteriores_a_la_apertura.txt`](docs/huellas_programas_posteriores_a_la_apertura.txt).
- Contraste de la HE1: código en [`src/he1_contraste.py`](src/he1_contraste.py), corrida en [`logs/he1_contraste_20261126_185222_125183.log`](logs/he1_contraste_20261126_185222_125183.log) y resultado en [`logs/metrics_he1.txt`](logs/metrics_he1.txt).
- Ramas originales: `enmienda-1-prerregistro` a `enmienda-7-prerregistro`, `enmienda-9-prerregistro`, [`he1-contraste`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/he1-contraste) y [`huellas-posteriores-apertura`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/huellas-posteriores-apertura).
- La Enmienda 8 no tiene rama propia. Está en las ramas `he1-contraste` y `enmienda-9-prerregistro`.

---

## 3. Cómo volver a ejecutarlo

Se requiere Python 3.13 y una credencial de PhysioNet con acceso a MIMIC-IV v3.1 y MIMIC-IV-Note v2.2. El prototipo y las pruebas no necesitan MIMIC-IV.

```bash
pip install -r requirements.txt
pip install -r prototipo/requirements.txt   # pytest y streamlit, para el prototipo
cp .env.example .env          # completar MIMIC_DIR, MIMIC_NOTE_DIR y ETIQUETAS_DIR
python src/run_pipeline.py    # ingesta, preprocesado, EDA, baseline y features
python src/experimentos_datos.py   # y así cada programa siguiente, en el orden del índice
python -m pytest tests        # 89 pruebas del prototipo
python -m prototipo.modelo_demo && streamlit run prototipo/app.py
```

---

## 4. Estructura del repositorio

```
config/       diseño de cada experimento, fijado antes de correr
data/         bitácora con las huellas de los datos y catálogos del Anexo N.° 02 (sin datos de MIMIC-IV)
docs/         prerregistro, enmiendas, huellas y presentación del Sprint 1
entregables/  documentos entregados por semana
latencia/     medición de latencia y sus resultados
logs/         un registro por corrida, con fecha y hora
notebooks/    12 cuadernos ejecutados, en orden
prototipo/    sistema de detección, revisión y Matriz de priorización
reportes/     resultados en JSON y CSV, y figuras
slides/       informe y presentación del examen parcial
src/          programas de cada semana
tests/        89 pruebas del prototipo
```

Licencia: uso académico, Universidad Nacional de Ingeniería (UNI). Los datos de MIMIC-IV se rigen por el acuerdo de uso (DUA) de PhysioNet y no forman parte de este repositorio. No se publica texto clínico.
