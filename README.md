<p align="left"><img src="docs/sprint1/logo_uni.png" alt="Universidad Nacional de Ingeniería" height="70"></p>

# 🏥 Detección de eventos adversos en epicrisis (MIMIC-IV) para su priorización con el Modelo GEMSES

Proyecto de investigación (Maestría en IA – UNI): un pipeline de PLN y aprendizaje automático que detecta, en la nota de alta hospitalaria, si la hospitalización tuvo un evento adverso. Es la base para priorizar esos eventos con la Matriz de Priorización del Modelo GEMSES.

Este repositorio forma parte del curso **Proyecto de Investigación II (MIA 403)**, dictado como **MIA-14 Trabajo de Investigación II**. Universidad Nacional de Ingeniería · Facultad de Ingeniería Industrial y de Sistemas · Unidad de Posgrado · Maestría en Inteligencia Artificial · ciclo 2026-2, sección B.

**Presentación del Sprint 1:** https://carlosperez100.github.io/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/sprint1/

---

## 👥 Autores
- Carlos Pérez Pérez – [@carlosperez100](https://github.com/carlosperez100) · carlosperez100@gmail.com
- Docente: Dr. Ing. Glen Dario Rodríguez Rafael – [@GlenRodriguez](https://github.com/GlenRodriguez)

**Track:** A (venía de Proyecto I con un modelo entrenado, pero con un pipeline no reproducible; en el Sprint 1 se migró y se ordenó).

---

## 📊 Dataset
| | MIMIC-IV-Note v2.2 (texto) | MIMIC-IV v3.1 (diagnósticos) |
|---|---|---|
| **Fuente** | [PhysioNet – MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/) (acceso con credencial y DUA) | [PhysioNet – MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) (acceso con credencial y DUA) |
| **Archivo** | `note/discharge.csv.gz` (1 139.2 MB) | `hosp/diagnoses_icd.csv.gz` (33.6 MB) |
| **Registros** | 331 793 epicrisis de 145 914 pacientes | 545 497 hospitalizaciones con diagnóstico |
| **Variables usadas** | `note_id`, `subject_id`, `hadm_id`, `text` | `hadm_id`, `icd_code`, `icd_version` |
| **Versión usada** | archivo del 11/05/2026 | archivo del 14/05/2026 |
| **Hash (SHA-256)** | `27bc552edaf81c2af322040cb7e8eb36417173b23c79405bb92fcf73bef2dbc5` | `47665a41b2a3ad990d6f314062d5bd6d29d467b0fd402dd94662044ec8b073d2` |

- **Variable objetivo `y` (0/1):** 1 si la hospitalización tiene un código CIE de semántica causal explícita de evento adverso (estrato A1, con equivalencias CIE-10-CM y familias CIE-9). Las tablas de etiquetas se registran con su hash en [`data/bitacora_datos.csv`](data/bitacora_datos.csv).
- **Corpus de trabajo:** 70 000 epicrisis (37 692 positivas) emparejadas por época de codificación. Partición por paciente: 55 915 de entrenamiento y 14 085 de test, con 0 pacientes compartidos.
- **Prevalencia real del evento en MIMIC-IV:** 20.12 % de las 545 497 hospitalizaciones con diagnóstico (109 775) y 27.59 % de las 331 604 que tienen epicrisis, que son las que el modelo puede leer (ver el EDA, punto 4.1).
- **Ética:** MIMIC está bajo el DUA de PhysioNet; no se redistribuye y no se publica texto clínico. Todo archivo de datos está excluido por `.gitignore`.

---

## 🗂️ Estructura del repositorio
```
data/
 ├── catalogos/               # catálogo de los 231 eventos del Anexo 02, tabla de la etiqueta y equivalencia validada con los eventos oficiales
 ├── raw/                     # vacío en git: MIMIC se lee desde la ruta del .env (DUA)
 ├── interim/                 # etiquetas copiadas y época CIE (salida de la ingesta) y cachés de las etapas siguientes, como las liberadas de D3
 ├── processed/               # dataset.parquet, splits.csv y modelos (fuera de git)
 └── bitacora_datos.csv       # versionado de datos: fuente, fecha, SHA-256 y tamaño
notebooks/
 ├── 01_EDA_sprint1.ipynb     # primera versión del EDA (semana 3)
 ├── 02_EDA_semana4.ipynb     # EDA desplegada (src/eda.py) y, en la sección 7, el feature engineering (src/experimentos_fe.py)
 ├── 03_sprint2_semana6_variantes_datos.ipynb   # variantes de los datos y diagnósticos (semana 6)
 ├── 04_sprint3_semana7_hiperparametros.ipynb   # búsqueda de hiperparámetros, aleatoria y bayesiana (semana 7)
 ├── 05_sprint3_semana7_importancia_variables.ipynb   # importancia de variables del modelo vigente (semana 7)
 ├── 06_sprint3_semana7_completo.ipynb   # semana 7 completa en un solo cuaderno ejecutado: hiperparámetros, importancia, equivalencia validada y variante D3
 ├── 07_sprint3_semana8_hiperparametros_pruning.ipynb   # búsqueda con pruning, registro de ensayos, artefactos y curva de aprendizaje (semana 8)
 ├── 08_sprint4_semana11_mejora_modelo.ipynb   # otro algoritmo (NB-LR) y otra arquitectura (fusión tardía) frente a la referencia (semana 11)
 ├── 09_sprint5_semana12_subgrupos.ipynb   # análisis por subgrupos y mejora E3 (semana 12)
 ├── 10_sprint5_semana13_slices.ipynb   # slices problemáticos, causa probable y mitigación E4 (semana 13)
 └── 11_sprint5_semana13_ablacion.ipynb   # experimento obligatorio del último sprint: ablación por grupos de atributos (semana 13)
src/
 ├── run_pipeline.py          # orquestador: ingesta → preprocesado → eda → baseline → features
 ├── ingesta.py               # script de ingesta (idempotente, con hash)
 ├── preprocesado.py          # limpieza, emparejamiento y partición por paciente
 ├── eda.py                   # EDA reproducible con log automático y figuras (semana 4)
 ├── eda_variables.py         # EDA de las variables de la hospitalización y de los eventos del Anexo 02
 ├── eda_texto.py             # EDA del contenido del texto: secciones y vocabulario
 ├── baseline.py              # Dummy + regresión logística (+ referencia de la tesis)
 ├── reporte_baseline.py      # escribe logs/metrics_baseline.txt y las matrices de confusión
 ├── variables_dominio.py     # 18 variables de paciente, servicio, hospitalización y atención (semana 5)
 ├── features.py              # bloques de atributos A, B y C y configuraciones de la ablación (semana 5)
 ├── experimentos_fe.py       # validación cruzada por paciente, test, figura y metrics_fe.txt (semana 5)
 ├── variantes_datos.py       # marcas de etiqueta dudosa y variantes D0, D1 y D2 (semana 6)
 ├── experimentos_datos.py    # variantes de los datos y diagnósticos del modelo (semana 6); figuras en figuras_datos.py
 ├── experimentos_hp.py       # búsqueda de hiperparámetros aleatoria y bayesiana, confirmación y test (semana 7); figuras en figuras_hp.py
 ├── experimentos_hp_pruning.py  # la búsqueda con pruning por fold, respaldo, importancia de hiperparámetros, curva de aprendizaje y modelos (semana 8); figuras en figuras_hp_pruning.py
 ├── importancia_variables.py # importancia por permutación de bloques y variables, y coeficientes de términos filtrados (semana 7); figuras en figuras_imp.py
 ├── negativas_liberadas.py   # hospitalizaciones que libera la equivalencia validada como posibles negativas (variante D3, semana 7)
 ├── experimentos_d3.py       # D2 frente a D3 en los 5 folds y en test, con la evaluación común y la ampliada (semana 7)
 ├── perfil_liberadas.py      # perfil de las liberadas frente a las negativas y las positivas CIE-10 del corpus, sin modelo (semana 7)
 ├── experimentos_semana11.py # NB-LR y fusión tardía frente a la referencia (semana 11)
 ├── analisis_subgrupos_semana12.py  # análisis por subgrupos y mejora E3 (semana 12)
 ├── he1_contraste.py         # contraste de la HE1 en test: texto frente a variables de contexto
 ├── slices_semana13.py       # slices problemáticos, causas y mitigación E4 (semana 13)
 ├── ablacion_semana13.py     # ablación por grupos de atributos (semana 13)
 └── utils.py                 # configuración, logging y hash
config/config.yaml            # semilla, split e hiperparámetros
config/semana11_mejora.yaml, semana12_subgrupos.yaml, semana13_slices.yaml, semana13_adicional.yaml y semana13_ablacion.yaml   # diseños de los experimentos de las semanas 11 a 13
logs/                         # logs por etapa, metrics_baseline.txt, metrics_eda.txt, metrics_fe.txt, metrics_datos.txt, metrics_hp.txt, metrics_importancia.txt, metrics_d3.txt, metrics_hp_pruning.txt y hpo_runs.csv (registro de los ensayos de las semanas 7 y 8)
reportes/                     # resultados en JSON y CSV, y figuras
models/                       # modelos .joblib de la semana 8, fuera de git (SHA-256 en reportes/hp_pruning_resultados.json)
slides/                       # presentación de resultados del sprint
entregables/                  # entregables por semana (diseño del pipeline de la semana 2, matrices de consistencia de las semanas 3, 7 y 12, esta última con la generalización fuera de la muestra, roadmap, guion de la demo y experimentos del último sprint en la semana 13)
docs/                         # GitHub Pages
README.md
requirements.txt
.env.example
.gitignore
```

---

## ⚙️ Requisitos
- Python 3.13. Probado en Windows 11 con 15.6 GB de RAM (el corpus se limita a 70 000 notas por memoria; ver `n_max` en `config/config.yaml`).
- Credencial PhysioNet con acceso a MIMIC-IV v3.1 y MIMIC-IV-Note v2.2.

```bash
pip install -r requirements.txt
cp .env.example .env     # completar MIMIC_DIR, MIMIC_NOTE_DIR y ETIQUETAS_DIR
```

---

## 🚀 Cómo ejecutar el pipeline
Todo de una vez (unos 45 min en CPU):
```bash
python src/run_pipeline.py
```
O etapa por etapa:

1. **Ingesta de datos**
   ```bash
   python src/ingesta.py
   ```
   - Verifica las fuentes, calcula SHA-256 y escribe `data/bitacora_datos.csv`. La segunda ejecución no repite nada.

2. **Preprocesamiento**
   ```bash
   python src/preprocesado.py
   ```
   - Arma positivos y negativos emparejados por época, recupera el texto, limpia y hace la partición por paciente (semilla 42).
   - Guarda en `data/processed/` y deja los conteos de cada paso en `logs/preprocesado_*.log`.

3. **EDA (análisis exploratorio de datos)**
   ```bash
   python src/eda.py
   ```
   - Calidad, variables de la hospitalización (faltantes, numéricas, categóricas y modelo de contexto), texto (largo, secciones, vocabulario y fugas), variable objetivo (prevalencia real, drift y ruido de la etiqueta), eventos del Anexo 02 y correlaciones; escribe `logs/eda_*.log`, `logs/metrics_eda.txt`, `reportes/eda_resumen.json`, `reportes/eda_eventos_231.csv` y las figuras `reportes/figuras/fig_eda_*.png`. Tarda unos 4 minutos.
   - Además de la salida del preprocesado, lee de `MIMIC_DIR` las tablas `admissions`, `patients`, `diagnoses_icd`, `d_icd_diagnoses`, `drgcodes`, `services` e `icustays`, y de `MIMIC_NOTE_DIR` la lista de hospitalizaciones con epicrisis.

4. **Entrenamiento baseline (Dummy / regresión logística)**
   ```bash
   python src/baseline.py                  # incluye la referencia de la tesis (~33 min más)
   python src/baseline.py --sin-referencia # solo los baselines
   ```
   - Genera `logs/metrics_baseline.txt`, `reportes/baseline_resultados.json` y las figuras de `reportes/figuras/`.

5. **Feature engineering (semana 5)**
   ```bash
   python src/experimentos_fe.py           # o: python src/run_pipeline.py --desde features
   ```
   - Calcula las variables de dominio (la primera vez lee `admissions`, `services`, `transfers`, `icustays`, `prescriptions` y `microbiologyevents`; unos 2 minutos, luego queda en caché), corre la ablación A, A+B, A+C y A+B+C con validación cruzada por paciente y mide cada configuración una vez en test.
   - Escribe `logs/metrics_fe.txt`, `reportes/fe_resultados.json`, `reportes/fe_folds.csv` y `reportes/figuras/fig_fe_pr.png`. Tarda unas 2 horas en CPU.

---

## 📈 Resultados (Semana 3, ejecución del 30/09/2026)
- **EDA inicial** en `notebooks/01_EDA_sprint1.ipynb`, con tres decisiones accionables para el Sprint 2.
- **Métrica central: PR-AUC**, junto con F1 de la clase positiva y Recall. El dummy que siempre dice «sí» obtiene F1 = 0.698, porque el test tiene 53.7 % de positivas; por eso el F1 solo no basta.

| Modelo (test) | F1 (+) | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Dummy (más frecuente) | 0.698 | 1.000 | 0.537 | 0.500 |
| Dummy (estratificado) | 0.550 | 0.555 | 0.541 | 0.510 |
| **Regresión logística TF-IDF** | **0.791** | **0.771** | **0.879** | **0.864** |
| Referencia: modelo de la tesis (LinearSVC) | 0.778 | 0.762 | 0.861 | 0.843 |

- **Reproducibilidad:** el pipeline vuelve a obtener el modelo de la tesis (sensibilidad 0.7623, especificidad 0.7699, ROC-AUC 0.8426) con diferencia 0.0000.
- **Logs de resultados:** [`logs/metrics_baseline.txt`](logs/metrics_baseline.txt).
- **Trazabilidad:** cada cifra de esta sección y de la presentación tiene su fuente en [`reportes/TRAZABILIDAD_SPRINT1.md`](reportes/TRAZABILIDAD_SPRINT1.md); las del EDA de la semana 4 salen de [`reportes/eda_resumen.json`](reportes/eda_resumen.json).
- **Gráficos:** [curvas ROC y precisión-recall](reportes/figuras/fig_baseline_roc_pr.png) · [matrices de confusión](reportes/figuras/fig_matrices_confusion.png).
- **Slides de resultados:** [`slides/`](slides/) y la [presentación en línea](https://carlosperez100.github.io/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/sprint1/).

---

## 🔎 EDA reproducible (Semana 4 · rama `sprint1-eda`)
Entregable «Github con el EDA». El análisis se ejecuta con un solo comando y deja registrado cada paso:

```bash
python src/eda.py
```

Lee el corpus que deja el preprocesado (70 000 epicrisis de 48 669 pacientes, partición por paciente con semilla 42) y lo analiza en cuatro frentes: las **variables de cada hospitalización** (21 variables: 19 tomadas de seis tablas de MIMIC-IV y 2 de la propia nota), el **texto de la epicrisis**, la **variable objetivo** (cuánto evento hay en realidad y qué tan limpia es la etiqueta) y los **231 eventos del Anexo 02**. Termina en tres decisiones para el siguiente sprint.

En cada corrida escribe un log con hora (`logs/eda_*.log`), el resumen [`logs/metrics_eda.txt`](logs/metrics_eda.txt), todas las cifras en [`reportes/eda_resumen.json`](reportes/eda_resumen.json), una fila por evento del catálogo en [`reportes/eda_eventos_231.csv`](reportes/eda_eventos_231.csv) y las figuras de esta sección. Solo produce agregados: ningún texto clínico sale del equipo. Las cifras son de la ejecución del 09/10/2026 y describen el corpus completo, train y test; lo que se ajusta con los datos (el vocabulario y el modelo de contexto) se ajusta solo con train.

EDA desplegada: [`notebooks/02_EDA_semana4.ipynb`](notebooks/02_EDA_semana4.ipynb), con las tablas y las figuras de esta corrida y, en su sección 7, el feature engineering de la semana 5. El cuaderno `01_EDA_sprint1.ipynb` conserva la primera versión, la de la semana 3.

### Flujo del análisis
![Flujo del EDA y resultado de cada paso](reportes/figuras/fig_eda_flujo.png)

Cada caja corresponde a un paso del análisis, con la pregunta que responde y su resultado. Código de color: **azul**, dato descriptivo; **verde**, riesgo revisado y controlado; **ámbar**, hallazgo que pide una acción. La figura la genera el propio script con los resultados de la corrida.

### Lo que cambia respecto de la versión anterior
La primera versión de este EDA solo miraba el texto. Al incorporar las variables de la hospitalización y revisar la etiqueta, se corrigieron tres conclusiones de esa versión:

- **La «fuga de códigos CIE» no existe.** El patrón que se usó (letra, dos dígitos, punto y decimales) contaba sobre todo cadenas como `T98.2`, que por su valor son temperaturas y no códigos (punto 3.3).
- **La estabilidad en el tiempo era un efecto del muestreo.** En el corpus hay alrededor de 53.8 % de positivas en todos los periodos porque se toma una proporción fija de negativas por cada positiva. En la base, la proporción real de eventos baja de 31.1 % a 21.6 % al pasar de CIE-9 a CIE-10 (punto 4.1).
- **La prevalencia real no es 20.1 %.** Ese valor divide entre todas las hospitalizaciones, tengan o no epicrisis. Entre las que tienen epicrisis, que son las que el modelo puede leer, es 27.6 %.

### 1 · Los datos: calidad, balance y partición
![Distribuciones del corpus](reportes/figuras/fig_eda_distribuciones.png)

El corpus no tiene nulos en sus columnas ni duplicados de nota, hospitalización o texto. La epicrisis tiene una mediana de 9 932 caracteres y 1 515 palabras; 1 933 notas (2.8 %) son atípicas por largo y se conservan porque son notas reales. Cada paciente aporta 1.44 notas en promedio. Entre las variables de la hospitalización hay 11 estancias negativas (la hora de alta registrada es anterior a la de ingreso; 9 son de pacientes fallecidos).

Train y test se parecen, como se espera de una partición aleatoria por paciente:

| | Epicrisis | % con evento | Mediana de edad | Mediana de estancia (días) | Mediana del largo | % hombres | % con UCI | % en CIE-10 |
|---|---|---|---|---|---|---|---|---|
| Train | 55 915 | 53.9 | 64 | 3.88 | 9 915 | 49.3 | 21.7 | 28.6 |
| Test | 14 085 | 53.7 | 63 | 3.88 | 10 001 | 50.0 | 21.3 | 30.0 |

La única diferencia que conviene vigilar está en la época: en test, el 30.8 % de las positivas y el 29.2 % de las negativas son de CIE-10 (en train, 28.5 % y 28.9 %), y el AUC de la época sola es 0.508 en test.

### 2 · Las variables de cada hospitalización
Cada epicrisis se une por hospitalización con las tablas `admissions`, `patients`, `diagnoses_icd`, `drgcodes`, `services` e `icustays` de MIMIC-IV. Para cada variable se registra de dónde sale, en qué momento de la atención se conoce y para qué se puede usar: una variable que se conoce después del alta, o que sale de la misma codificación que la etiqueta, no puede ser predictor.

| Variable | Tipo | Tabla de MIMIC-IV | Se conoce en | Uso en el proyecto | % sin dato |
|---|---|---|---|---|---|
| Edad al ingreso | numérica | patients, admissions | ingreso | descripción y sesgo | 0.0 |
| Sexo | categórica | patients | ingreso | descripción y sesgo | 0.0 |
| Raza o etnia (agrupada) | categórica | admissions | ingreso | descripción y sesgo | 3.7 |
| Tipo de seguro | categórica | admissions | ingreso | descripción y sesgo | 1.1 |
| Idioma inglés | binaria | admissions | ingreso | descripción y sesgo | 0.2 |
| Estado civil | categórica | admissions | ingreso | descripción | 2.3 |
| Tipo de ingreso | categórica | admissions | ingreso | control | 0.0 |
| Servicio al ingreso | categórica | services | ingreso | control y evaluación por subgrupo | 0.0 |
| Horas en emergencia | numérica | admissions | ingreso | control | 33.2 |
| Periodo de atención (año aproximado) | categórica | patients, admissions | ingreso | drift temporal | 0.0 |
| Paso por UCI | binaria | icustays | estancia | control (puede ser consecuencia del evento) | 0.0 |
| Estancia hospitalaria (días) | numérica | admissions | alta | proxy de la dimensión Tiempo de GEMSES; no es predictor | 0.0 |
| Destino al alta | categórica | admissions | alta | descripción | 12.5 |
| Fallecimiento hospitalario | binaria | admissions | alta | desenlace; no es predictor | 0.0 |
| Alta contra indicación médica | binaria | admissions | alta | proxy de la dimensión Satisfacción de GEMSES | 12.5 |
| Reingreso dentro de 30 días | binaria | admissions | después del alta | proxy de la dimensión Satisfacción de GEMSES | 0.0 |
| Número de diagnósticos codificados | numérica | diagnoses_icd | codificación | contaminada por la etiqueta; no es predictor | 0.0 |
| Severidad APR-DRG (1 a 4) | numérica | drgcodes | codificación | insumo del proxy de la dimensión Costos de GEMSES (DRG); contaminada por la etiqueta | 21.2 |
| Largo de la epicrisis | numérica | nota de alta | alta | control del atajo por largo | 0.0 |
| Epicrisis del mismo paciente en el corpus | numérica | nota de alta | corpus | control | 0.0 |
| Época de codificación (CIE-9 o CIE-10) | categórica | diagnoses_icd | codificación | confusor | 0.0 |

#### 2.1 · Datos faltantes
![Datos faltantes por variable](reportes/figuras/fig_eda_faltantes.png)

Cuatro variables superan el 5 % de faltantes: horas en emergencia (33.2 %), severidad APR-DRG (21.2 %), destino al alta y alta contra indicación médica (12.5 %; la segunda se deriva de la primera). En la raza, las respuestas «desconocida», «no se pudo obtener» y «el paciente no quiso responder» se cuentan como dato faltante (3.7 %).

El faltante depende del tipo de ingreso (con el código de MIMIC-IV). El destino al alta falta en el 96.8 % o más de tres tipos de ingreso en observación (`AMBULATORY OBSERVATION`, `EU OBSERVATION` y `DIRECT OBSERVATION`) y en el 0.2 % o menos del resto. Las horas en emergencia faltan en el 99.9 % de los ingresos `SURGICAL SAME DAY ADMISSION` y en el 4.2 % de los `EW EMER.`. Tampoco se reparte igual entre las clases: cuando falta el destino al alta, el 31.7 % de las epicrisis tiene evento; cuando no falta, el 57.0 %.

El faltante no es aleatorio y lleva información sobre el tipo de atención. Por eso no se imputa con un valor central: en las variables categóricas se conserva como una categoría más, «Sin dato», y así entra en todas las medidas de asociación.

#### 2.2 · Variables numéricas
![Variables numéricas por clase](reportes/figuras/fig_eda_numericas.png)

| Variable | Media | Desv. | Mín. | Q1 | Mediana | Q3 | Máx. | Atípicos (IQR) | Mediana sin evento | Mediana con evento | AUC sola |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Edad (años) | 62.36 | 17.79 | 18 | 51 | 64 | 76 | 103 | 0.00 % | 61 | 66 | 0.583 |
| Estancia (días) | 6.14 | 8.12 | −0.95 | 1.99 | 3.88 | 6.98 | 230.69 | 8.11 % | 2.88 | 5.00 | 0.677 |
| Horas en emergencia | 7.67 | 5.58 | 0.00 | 4.58 | 6.33 | 8.85 | 139.33 | 7.15 % | 6.43 | 6.25 | 0.486 |
| N.º de diagnósticos | 13.59 | 7.63 | 1 | 8 | 12 | 18 | 57 | 2.11 % | 9 | 15 | 0.740 |
| Severidad APR-DRG | 2.52 | 0.92 | 1 | 2 | 3 | 3 | 4 | 0.00 % | 2 | 3 | 0.662 |
| Largo de la nota (caracteres) | 10 684 | 4 643 | 353 | 7 453 | 9 932 | 13 024 | 58 156 | 2.76 % | 9 185 | 10 717 | 0.606 |
| Epicrisis del mismo paciente | 2.32 | 2.40 | 1 | 1 | 1 | 3 | 27 | 5.55 % | 1 | 2 | 0.566 |

Los atípicos se cuentan con la regla de 1.5 veces el rango intercuartílico, y la última columna es el AUC que se obtiene usando solo esa variable (0.5 es no separar las clases). La última fila se calcula por nota, por eso su media (2.32) es mayor que las 1.44 notas por paciente del punto 1.

Las hospitalizaciones con evento tienen más diagnósticos codificados (mediana de 15 frente a 9), estancias más largas (5.0 frente a 2.9 días), más severidad y más edad (66 frente a 61 años). Las horas en emergencia no separan las clases. La edad máxima es 103 años, pero las edades más altas no son exactas: según la descripción de MIMIC-IV en PhysioNet, la base asigna 91 años a los pacientes que tenían más de 89 en su año de referencia.

El número de diagnósticos y la severidad APR-DRG son las variables que más separan, pero se calculan con los mismos códigos de los que sale la etiqueta: usarlas como predictores sería fuga. Se reportan para describir la población, y la estancia queda como proxy de la dimensión Tiempo de la matriz GEMSES.

#### 2.3 · Variables categóricas
![Variables categóricas por clase](reportes/figuras/fig_eda_categoricas.png)
![Asociación entre variables categóricas](reportes/figuras/fig_eda_asociacion.png)

La primera figura da el porcentaje de epicrisis con evento en cada categoría y la V de Cramér de cada variable con la etiqueta (0 es ninguna asociación; 1, asociación total). Las categorías con menos de 50 casos se agrupan en «Otros». La segunda es la matriz de asociación entre las variables categóricas, con la variable objetivo en la última fila.

Las asociaciones más fuertes con la etiqueta son las del destino al alta (V = 0.317), el servicio (0.225), el tipo de ingreso (0.196), el grupo de edad (0.148) y el paso por UCI (0.144). La del alta contra indicación médica (0.169) viene de su categoría «Sin dato», que es la misma del destino al alta. Por servicio (con el código de MIMIC-IV), el evento va de 10.1 % en `OBS` y 13.2 % en `PSYCH` a 71.6 % en `VSURG` y 71.7 % en `TRAUM`. Por edad, de 39.0 % en 18 a 44 años a 61.9 % en 80 o más. Por sexo casi no cambia (52.4 % en mujeres y 55.3 % en hombres; V = 0.029). Por seguro, 59.7 % en Medicare frente a 46.7 % en Medicaid; por raza, 55.9 % en pacientes blancos, 46.4 % en negros y 44.9 % en hispanos.

Entre las variables, y aparte de las que se definen una a partir de otra, la asociación más alta es la del tipo de ingreso con la época de codificación (V = 0.579): el reparto de los tipos de ingreso cambia entre épocas (`EW EMER.` es el 57.1 % de las epicrisis de CIE-9 y el 19.6 % de las de CIE-10; `OBSERVATION ADMIT`, el 0.9 % y el 40.2 %). Siguen el paso por UCI con el destino al alta (0.394) y el seguro con el grupo de edad (0.380).

Las epicrisis con y sin evento no vienen del mismo tipo de paciente. Las negativas tienen más pacientes jóvenes y más ingresos en observación, y casi todas las notas de los servicios `PSYCH` y `OBS` son negativas. Es un riesgo de sesgo: el modelo puede rendir distinto por subgrupo, así que las métricas se reportarán también por servicio, tipo de ingreso, sexo, grupo de edad, raza y seguro.

#### 2.4 · ¿Cuánto se acierta sin leer la nota?
![Modelo de contexto frente al modelo de texto](reportes/figuras/fig_eda_contexto.png)

Se ajustó en train una regresión logística que no lee el texto, sin buscar hiperparámetros, y se midió en el mismo test del baseline. Tiene dos versiones: con lo que se sabe al ingreso (edad, sexo, raza, seguro, estado civil, tipo de ingreso y servicio) y con lo que se sabe al alta (se añaden estancia, largo de la nota y destino al alta). No incluye el número de diagnósticos ni la severidad APR-DRG.

| Modelo (test) | ROC-AUC | IC 95 % | PR-AUC |
|---|---|---|---|
| Siempre «sí» | 0.500 | | 0.537 |
| Contexto al ingreso, sin texto | 0.693 | 0.683 a 0.701 | 0.708 |
| Contexto al alta, sin texto | 0.760 | 0.752 a 0.769 | 0.782 |
| Texto de la epicrisis (logística TF-IDF del baseline) | 0.864 | 0.858 a 0.869 | 0.879 |

El intervalo de confianza de los modelos de contexto se obtuvo remuestreando pacientes del test; el del modelo de texto es el que reporta el baseline. Sin leer una sola palabra de la nota ya se separan las clases con un ROC-AUC de 0.693 al ingreso y de 0.760 al alta. El modelo de texto llega a 0.864, pero este resultado obliga a preguntarse cuánto de eso viene de reconocer el tipo de paciente y cuánto de reconocer el evento. Este hallazgo sustenta la decisión 3.

### 3 · El texto de la epicrisis

#### 3.1 · Largo de la nota (atajo)
![Largo de la nota por clase y por decil](reportes/figuras/fig_eda_largo.png)

Las notas con evento son más largas (mediana de 10 717 frente a 9 185 caracteres). El largo solo da un AUC de 0.606, y la proporción de positivas sube de 44.0 % en el decil más corto a 76.5 % en el más largo. Hay un riesgo moderado de que el modelo aprenda «nota larga = evento». El largo se mueve junto con la estancia (Spearman 0.468) y con el número de diagnósticos (0.559): una hospitalización larga y compleja produce una nota larga.

#### 3.2 · Secciones y vocabulario
![Secciones de la epicrisis y términos que más distinguen a cada clase](reportes/figuras/fig_eda_texto.png)

Se buscó en cada nota la presencia de 16 encabezados habituales de la epicrisis de MIMIC-IV, que es el equivalente a los datos faltantes dentro del texto. Catorce de los 16 están en más del 95 % de las notas y el 67.8 % de las notas trae los 16. El que más falta es el curso hospitalario (*Brief Hospital Course*, 88.1 %) y el que más cambia entre clases es el diagnóstico de alta (*Discharge Diagnosis*: 94.2 % con evento y 96.8 % sin evento). El número de secciones no separa las clases (AUC 0.493): la estructura de la nota es la misma en las dos y no es un atajo.

Para el vocabulario se contaron, solo en train, los 5 271 términos que aparecen en al menos el 1 % de las notas, y se ordenaron por cuánto más aparecen en una clase que en la otra (razón de odds dividida entre su error estándar, para que un término raro no quede arriba solo por ser raro).

- **Más propios de las notas con evento:** *facility* (63.8 % de las notas con evento y 38.2 % de las notas sin evento), *vancomycin*, *fracture*, *extended*, *wound*, *line*, *cefepime*, *placement*, *picc*, *culture*, *placed*, *cultures*, *rehab*, *fall* y *complicated*.
- **Más propios de las notas sin evento:** *independent* (42.3 % y 58.2 %), *ambulatory*, *prosody*, *home*, *psychiatric*, *knowledge*, *psychiatrist*, *cocaine*, *behavior*, *mthdone*, *judgment*, *suicidal*, *factors*, *thoughts* y *legal*.

El vocabulario confirma los dos hallazgos del punto 2. Del lado del evento hay palabras ligadas a complicaciones (*wound*, *complicated*) y a infecciones y catéteres (*vancomycin*, *cefepime*, *picc*, *line*), que también describen a un paciente complejo; y hay palabras del destino del paciente (*facility*, *rehab*, *extended*) y de las caídas con fractura (*fall*, *fracture*), que se revisan en el punto 4.2. Del lado sin evento no hay palabras de «ausencia de evento»: son términos de notas psiquiátricas (*psychiatric*, *suicidal*, *prosody*) y de pacientes que se van a casa caminando (*home*, *ambulatory*, *independent*). El modelo puede reconocer la clase negativa por la especialidad y por el estado funcional.

#### 3.3 · Fugas de información
- **Códigos CIE en el texto.** La versión anterior reportó cadenas con forma de código CIE-10 en el 4.95 % de las positivas y el 4.45 % de las negativas, y propuso enmascararlas. Al revisar qué captura ese patrón, el 72.5 % de las 4 241 coincidencias son `T95` a `T99` con un decimal (las más frecuentes, `T98.2`, `T98.1` y `T98.3`): por su valor son temperaturas corporales en grados Fahrenheit, y en el diccionario de diagnósticos de MIMIC-IV no existe ningún código T95 a T99. Se repitió la búsqueda solo con los códigos de las familias de las que sale la etiqueta, escritos con punto: con la forma de CIE-10 aparecen en 20 notas, todas positivas, y con la forma de CIE-9 en 24 (17 positivas y 7 negativas). Son 44 notas en total: el 0.10 % de las positivas y el 0.02 % de las negativas. La búsqueda es por patrón, y un número con la misma forma también cuenta, así que es una cota superior. No hay fuga, y la decisión de enmascarar se retira.
- **Pacientes.** Ningún paciente está a la vez en train y en test.

### 4 · La variable objetivo
La variable objetivo es binaria: la epicrisis corresponde, o no, a una hospitalización con un evento adverso. La etiqueta no se anotó a mano; sale de códigos de diagnóstico que el proyecto toma como señal de un daño causado por la atención. En la época CIE-10 son los códigos de la tabla del proyecto que pertenecen a estas familias: complicaciones de la atención médica y quirúrgica (T80 a T88), incidentes en la asistencia (Y63, Y65), procedimientos como causa de una reacción anormal (Y83, Y84), caídas (W00 a W19) y úlcera por presión (L89), más los efectos adversos de medicamentos en uso terapéutico y algunas complicaciones de procedimientos que se identifican por sus equivalentes en CIE-10-CM. En la época CIE-9 se usan cinco familias completas. Los códigos de condiciones como la insuficiencia renal aguda, la neumonía o la sepsis no dan etiqueta, porque la tabla de diagnósticos de MIMIC-IV no indica si la condición ya estaba presente al ingreso.

#### 4.1 · Balance, prevalencia real y drift
![Drift por periodo de atención](reportes/figuras/fig_eda_drift.png)
![Época de codificación por clase y prevalencia real por época](reportes/figuras/fig_eda_balance_epoca.png)

El corpus de modelado tiene 53.8 % de positivas (53.9 % en train y 53.7 % en test) porque se construye tomando una proporción fija de negativas por cada positiva dentro de cada época de codificación. Ese balance no es el de la realidad, así que se midió la proporción de eventos en toda la base:

| | Hospitalizaciones con diagnóstico | % con evento | Con epicrisis | % con evento entre las que tienen epicrisis |
|---|---|---|---|---|
| Todas | 545 497 | 20.12 | 331 604 | 27.59 |
| Época CIE-9 | 291 120 | 25.67 | 209 316 | 31.06 |
| Época CIE-10 | 254 377 | 13.77 | 122 288 | 21.64 |
| 2008-2010 | 103 317 | 25.35 | 70 862 | 31.12 |
| 2011-2013 | 116 824 | 25.11 | 85 637 | 30.31 |
| 2014-2016 | 116 967 | 22.83 | 87 640 | 27.78 |
| 2017-2019 | 113 866 | 16.44 | 79 789 | 21.90 |
| 2020-2022 | 94 523 | 9.32 | 7 676 | 21.60 |

Las fechas de MIMIC-IV están desplazadas (los ingresos del corpus figuran entre los años 2110 y 2211), así que el año real de cada hospitalización se aproximó con el grupo de años que la base asigna a cada paciente, con una precisión de más o menos un año.

De esta tabla se desprenden tres hallazgos:

1. **La prevalencia que corresponde al modelo es 27.6 %, no 20.1 %.** El modelo solo puede leer hospitalizaciones con epicrisis. Además, las tres fuentes de positivas no tienen la misma cobertura de notas: tienen epicrisis el 100 % de las positivas por códigos de la tabla (esa tabla se armó a partir de las notas), el 87.0 % de las de familias CIE-9 y el 55.2 % de las de equivalencias CIE-10-CM. El valor predictivo positivo «a prevalencia real» del baseline se calculó con 20.1 % y hay que recalcularlo.
2. **La etiqueta no es estable en el tiempo.** La proporción real de eventos baja de 31.1 % en 2008-2010 a 21.6 % en 2020-2022. La caída está en el cambio de codificación: dentro del mismo periodo 2014-2016, las hospitalizaciones codificadas en CIE-9 tienen 32.2 % de eventos y las codificadas en CIE-10, 21.2 %. La diferencia aparece con el cambio de codificación y no con el paso del tiempo, y la explica la definición de la etiqueta: familias completas en CIE-9 y una lista de códigos en CIE-10. Si en CIE-10 dieran etiqueta todos los códigos de esas familias, la proporción de eventos entre las hospitalizaciones con epicrisis sería 31.8 %, prácticamente la de CIE-9 (31.1 %).
3. **El muestreo por época iguala la proporción, no la definición.** En el corpus la época no separa las clases (AUC de la época sola = 0.500; 71.1 % CIE-9 y 28.9 % CIE-10 en ambas), y eso evita que el modelo aprenda la época en lugar del evento. Pero una positiva de CIE-9 y una de CIE-10 no significan lo mismo, y por eso las métricas se reportarán también por época.

En el corpus, lo que varía con los años es la forma de documentar: la mediana del largo de la nota sube de 8 826 caracteres en 2008-2010 a 11 182 en 2020-2022. El último periodo tiene solo 1 194 notas, así que sus métricas tendrán intervalos anchos.

#### 4.2 · Ruido de la etiqueta
Se revisó cada clase buscando casos que, por los códigos de la propia base, podrían estar mal puestos.

**Negativas con códigos de causa explícita.** De las 9 345 negativas de la época CIE-10, 805 (8.6 %) llevan un código de las mismas familias que dan la etiqueta, pero que no está en la tabla del proyecto: 451 un código de las familias T80 a T88, Y63, Y65, Y83, Y84, W00 a W19 o L89, y 368 un efecto adverso de medicamento (T36 a T50 con el carácter de efecto adverso). Los más frecuentes son el efecto adverso de glucocorticoides (T38.0X5A, 102 notas) y dos procedimientos quirúrgicos como causa de una reacción (Y83.8, 88 notas; Y83.1, 71 notas). En la época CIE-9, donde se usan las familias completas, no hay ninguna (0 de 22 963). Esas 805 notas ingresan al entrenamiento como negativas. Este hallazgo sustenta la decisión 1.

**Positivas que lo son solo por una caída.** 6 296 positivas (16.7 %) tienen como única evidencia un código de caída. Los códigos de caída son de causa externa: dicen que hubo una caída, no dónde ocurrió; el lugar va en otro código.

| | Positivas solo por caída | Con código de lugar | Lugar: hospital | Lugar: casa |
|---|---|---|---|---|
| Época CIE-10 | 2 010 | 1 706 | 159 (7.9 %) | 884 |
| Época CIE-9 | 4 286 | 1 630 | — | 813 |

Los códigos de lugar se tomaron con el título que tienen en el diccionario de MIMIC-IV: en CIE-10, Y92.23 (hospital) e Y92.0 (residencia privada); en CIE-9, E849.0 (accidentes en el hogar). Ninguno de los diez códigos de lugar de CIE-9 que trae el diccionario corresponde al hospital; el más cercano es E849.7 (accidentes en institución residencial), con 240 casos. En total, solo 159 de las 6 296 tienen el hospital como lugar de ocurrencia, y 2 960 no tienen código de lugar. Donde se conoce el lugar, lo más frecuente es la casa, es decir, una caída anterior al ingreso: no es un evento adverso de la atención. Explican buena parte de las diferencias por servicio del punto 2.3: son solo por caída el 74.2 % de las positivas de `TRAUM`, el 51.1 % de las de `NSURG` y el 47.7 % de las de `ORTHO`. Este hallazgo sustenta la decisión 2.

**Positivas de la familia de úlcera en CIE-9.** La familia que el proyecto llama «úlcera por presión» se define en CIE-9 como 707.x. De sus 2 736 positivas, 1 739 (63.6 %) no tienen ningún código 707.0x, que es el de úlcera por presión, y 1 652 de ellas tienen un código 707.1x, úlcera de miembro inferior. Es otra fuente de positivas que no corresponden al evento, y queda registrada como acción.

#### 4.3 · Naturaleza del evento
Para la segunda etapa del modelo las positivas se agrupan en seis naturalezas, que salen de la naturaleza asignada a cada código (es una agrupación propia del modelo, distinta de las 12 naturalezas del catálogo del punto 5). Se ven en el panel inferior derecho de la figura del punto 1.

| Naturaleza | Notas | En CIE-9 | En CIE-10 |
|---|---|---|---|
| Procedimiento | 17 209 | 13 005 | 4 204 |
| Cuidado del paciente | 10 305 | 7 155 | 3 150 |
| Medicación | 9 933 | 6 630 | 3 303 |
| Dispositivo médico | 1 198 | 0 | 1 198 |
| Infección nosocomial | 1 007 | 0 | 1 007 |
| Sistema/Organización | 130 | 0 | 130 |

Tres naturalezas existen solo en la época CIE-10, porque las familias de CIE-9 no las distinguen. Por la misma razón, ninguna positiva de CIE-9 tiene más de una naturaleza, frente al 17.1 % de las de CIE-10 (5.0 % en total). Sistema/Organización no se puede evaluar con 130 notas.

### 5 · Los 231 eventos del Anexo 02
El catálogo de los 231 eventos (12 naturalezas) y la tabla de códigos están versionados en [`data/catalogos/`](data/catalogos/). El resultado por evento, con una fila para cada uno de los 231, está en [`reportes/eda_eventos_231.csv`](reportes/eda_eventos_231.csv). La columna `nombre_oficial` del catálogo reproduce el nombre de cada evento según la tabla del Anexo 02 de la Directiva (páginas 30 a 38 del PDF), sin corregir su ortografía y uniendo con un espacio las líneas de una misma celda. La columna `nombre` conserva el nombre de trabajo del proyecto, con el que el EDA enlaza las tablas, y difiere del oficial en 72 eventos por sufijos que distinguen nombres repetidos, nombres acortados o resumidos, correcciones ortográficas o espacios.

La tabla de la etiqueta mezcla los números oficiales del Anexo 02 con números internos y reutiliza algunos; por ejemplo, el 301 identifica en ella tanto el error en el diagnóstico (Y65.8), que es su significado oficial, como una hemorragia postprocedimiento (T81.0). Por ello, [`data/catalogos/anexo02_equivalencia_cie10_oficial.csv`](data/catalogos/anexo02_equivalencia_cie10_oficial.csv) establece la equivalencia de cada código con los eventos oficiales. La propuesta se construyó con reglas explícitas a partir del título oficial del código en la CIE-10 de la OMS (versión 2019) o en la CIE-10-CM, y se validó código por código el 29 de octubre de 2026, en un instrumento de validación que registra cada decisión con su fecha; ese mismo día se precisó el alcance de 20 de esas decisiones y se corrigieron 3, lo cual consta en la columna `aclaracion_autor`. De los 223 códigos distintos, 131 quedaron con un evento oficial, que suman 60 eventos distintos, 24 solo con la naturaleza y 27 sin equivalente, y 41 se marcaron como no evento adverso. Con esas precisiones, la validación modificó la propuesta en 46 códigos y dejó sin cambio 177. En los códigos con evento, si el evento ocurrió durante la atención lo decide el contexto de la epicrisis y no el código. La columna `nota` señala los casos detectados de códigos de la OMS con otro alcance en la CIE-10-CM, con la que se codifica MIMIC-IV, y las descripciones de la tabla de la etiqueta que no corresponden al título del código. La equivalencia no modifica la etiqueta del modelo. Ninguno de los 41 códigos marcados como no evento adverso pertenece al estrato A1 ni a sus equivalencias CIE-10-CM, que, junto con las cinco familias CIE-9, son las fuentes de las positivas, de modo que ninguna positiva depende de ellos. Todos son del estrato A2, el cual no aporta positivas, pero excluye del sorteo de las negativas a las hospitalizaciones que los tienen. El efecto de liberar esas hospitalizaciones se evaluó como variante D3 en la semana 7.

![Del catálogo de 231 eventos a los datos](reportes/figuras/fig_eda_eventos_catalogo.png)

Se siguió a cada evento del catálogo hasta los datos, en cinco etapas que se contienen una a otra:

| Etapa | Eventos | % del catálogo |
|---|---|---|
| En el catálogo del Anexo 02 | 231 | 100 |
| Con código CIE-10 en las tablas del proyecto | 128 | 55 |
| Observados en alguna hospitalización de MIMIC-IV (época CIE-10) | 78 | 34 |
| Observados con un código de causa explícita, el que da la etiqueta | 23 | 10 |
| Presentes en las epicrisis positivas del corpus | 22 | 10 |

| Naturaleza (Anexo 02) | En el catálogo | Con código | Observados | Con código de causa explícita | En las positivas del corpus |
|---|---|---|---|---|---|
| Infección asociada | 49 | 31 | 27 | 3 | 2 |
| Procedimiento | 34 | 24 | 20 | 10 | 10 |
| Medicación | 33 | 17 | 6 | 2 | 2 |
| Historia clínica | 23 | 0 | 0 | 0 | 0 |
| Gestión organización | 21 | 12 | 7 | 3 | 3 |
| Cuidado del paciente | 19 | 10 | 8 | 2 | 2 |
| Sangre/hemoderivados | 19 | 13 | 2 | 2 | 2 |
| Comportamiento | 14 | 10 | 5 | 0 | 0 |
| Dispositivo médico | 9 | 4 | 3 | 1 | 1 |
| Nutrición | 6 | 5 | 0 | 0 | 0 |
| Diagnóstico | 2 | 2 | 0 | 0 | 0 |
| Insumos | 2 | 0 | 0 | 0 | 0 |
| **Total** | **231** | **128** | **78** | **23** | **22** |

**Qué código tiene cada evento.** De los 128 eventos con código, 54 tienen un código propio, 41 solo códigos que comparten con otro evento, 29 solo un código aproximado y 4 entran por la tabla de equivalencias CIE-10-CM. Los 103 restantes no tienen código: Historia clínica (23 eventos) e Insumos (2) no tienen ninguno, y Nutrición y Diagnóstico tienen código pero ningún caso. Según cómo puede detectarse cada evento, tienen código 62 de los 94 que se detectan por código CIE-10, 50 de los 60 que se detectan en el texto de las notas, 8 de los 11 que requieren variables estructuradas, 4 de los 23 que requieren auditar el registro y 4 de los 43 que no son detectables en MIMIC-IV.

**Qué evidencia hay de cada evento.** De los 78 eventos observados, 55 aparecen solo con códigos de condición, que el proyecto no usa como etiqueta porque pueden ser el motivo de ingreso. Solo 23 tienen algún caso con código de causa explícita, y 22 llegan a las positivas del corpus.

**Calidad de la tabla de códigos.** La tabla tiene 272 filas y 223 códigos. En 135 filas, todas tomadas de la CIE-10 de la OMS, el identificador del evento no es el del catálogo: en 68 no existe en el catálogo, en 60 corresponde a otra naturaleza y en 7 a otro evento de la misma naturaleza. Esas filas describen complicaciones (hemorragia tras un procedimiento, infección tras un procedimiento, úlcera por presión), pero no dicen a qué evento del catálogo corresponden. Por eso el conteo de 128 es un mínimo: de los 32 eventos que se detectan por código CIE-10 y quedan sin código, al menos 12 tienen su código en una de esas filas. No afecta a la etiqueta binaria ni a la naturaleza, que se asignan por código.

![Frecuencia por evento y origen de la etiqueta positiva](reportes/figuras/fig_eda_eventos_frecuencia.png)

**Frecuencia y origen de la etiqueta.** Contando también las complicaciones sin enlace, se observan 157 eventos en 76 118 hospitalizaciones de la época CIE-10 (tengan o no epicrisis), y 24 de ellos concentran el 80 % de los casos. El más frecuente, la falla renal aguda no especificada (19 705 hospitalizaciones), es una condición y no da etiqueta. Los que más aportan a la etiqueta son la reacción adversa al medicamento (14 090) y la caída de paciente (5 551).

En el corpus, de las 37 692 epicrisis positivas, 6 801 (18.0 %) tienen un evento del catálogo, 4 100 (10.9 %) una complicación sin enlace con el catálogo y 26 791 (71.1 %) vienen de la época CIE-9, donde la etiqueta solo distingue cinco familias: complicaciones de la atención (11 504), fármacos en uso terapéutico (6 630), caídas (4 419), úlcera de piel, 707.x (2 737) e incidentes asistenciales (1 501). De los 22 eventos del catálogo presentes en el corpus, solo 8 tienen 100 epicrisis o más y 7 tienen 30 o más en test.

En cuanto a la presencia de los 231 eventos en los datos, algo más de la mitad tiene código, un tercio se llega a observar, y solo uno de cada diez participa en la etiqueta con la que se entrena el modelo. Los eventos de historia clínica y de insumos no tienen código de diagnóstico, y los de comportamiento, nutrición y diagnóstico no aparecen con código de causa explícita: para ellos haría falta el texto de las notas u otras tablas. Con estos datos no se puede entrenar un clasificador por evento, y por eso el modelo trabaja en dos etapas: primero detección binaria y después naturaleza del evento.

### 6 · Correlaciones
![Correlaciones de Spearman](reportes/figuras/fig_eda_correlaciones.png)

Matriz de correlación de Spearman entre 12 variables y la variable objetivo, que va en la última fila; cada celda usa las epicrisis que tienen los dos datos. Con la etiqueta, las correlaciones más altas son las del número de diagnósticos (0.415), la estancia (0.306), la severidad APR-DRG (0.293), el largo de la nota (0.182), la edad (0.144) y el paso por UCI (0.144); la época de codificación da 0.000. Entre las variables, las más altas son severidad con número de diagnósticos (0.637), número de diagnósticos con largo de la nota (0.559) y estancia con largo de la nota (0.468).

Ninguna variable aislada explica la etiqueta, pero varias empujan en la misma dirección y están correlacionadas entre sí: describen al paciente complejo, con muchos diagnósticos, estancia larga y nota larga. Es la misma lectura del punto 2.4.

### Resumen de riesgos
| Riesgo | Evidencia | Estado |
|---|---|---|
| Desbalance | 53.8 % de positivas en el corpus; 27.6 % en las hospitalizaciones con epicrisis | PR-AUC como métrica central; recalcular el valor predictivo positivo con 27.6 % |
| Ruido en las negativas | 8.6 % de las negativas CIE-10 con un código de causa explícita que no está en la tabla | Decisión 1 |
| Ruido en las positivas | 16.7 % de las positivas solo por caída y solo 159 con el hospital como lugar; 1 739 positivas de la familia de úlcera en CIE-9 sin código de úlcera por presión | Decisión 2 y acción registrada |
| Mezcla de casos | Sin leer la nota se llega a ROC-AUC 0.693 (ingreso) y 0.760 (alta); el modelo de texto, 0.864 | Decisión 3 |
| Atajo por largo | AUC del largo solo = 0.606; positivas por decil de 44.0 % a 76.5 % | Decisión 3 |
| Sesgo por subgrupo | Evento de 10.1 % a 71.7 % según el servicio; V de Cramér 0.225 | Métricas por subgrupo |
| Drift de la etiqueta | Prevalencia real de 31.1 % en CIE-9 y 21.6 % en CIE-10; en el corpus queda igualada por el muestreo | Métricas por época y por periodo |
| Fuga de la etiqueta | Códigos de las familias de la etiqueta escritos en 44 notas (0.10 % de las positivas) | Controlado; no se enmascara |
| Fuga por paciente | 0 pacientes compartidos entre train y test | Controlado por la partición por paciente |
| Variables contaminadas | N.º de diagnósticos (AUC 0.740) y severidad APR-DRG (0.662) salen de la codificación | No se usan como predictores |
| Faltantes no aleatorios | Destino al alta falta en 12.5 %; 31.7 % de positivas cuando falta y 57.0 % cuando no | El faltante se conserva como categoría |
| Etiqueta débil | Sale de códigos de diagnóstico de facturación, no de una lectura clínica de la nota | Se declara como limitación |
| Cobertura del catálogo | 128 de 231 eventos con código; 22 en el corpus; 135 de 272 filas de la tabla sin enlace | Enlazar las filas; modelo por naturaleza |
| Clases raras | Sistema/Organización con 130 notas; tres naturalezas solo en CIE-10 | Evaluación por naturaleza y por época |

### Decisiones para el Sprint 2
1. **Excluir de la clase negativa las hospitalizaciones que tengan cualquier código de las familias de causa explícita** [preprocesado]. Hoy el 8.6 % de las negativas de la época CIE-10 lleva uno (805 de 9 345) y en CIE-9 ninguna. Control: ese porcentaje debe quedar en 0 % al regenerar el corpus; se reporta la PR-AUC antes y después.
2. **Dejar como positivas por caída solo las que tienen el hospital como lugar de ocurrencia y sacar las demás de las dos clases** [preprocesado]. Hoy 6 296 positivas (16.7 %) lo son solo por un código de caída y solo 159 tienen el hospital como lugar; las demás ocurrieron en otro lugar, no tienen código de lugar (2 960) o son de la época CIE-9, que no tiene un código de lugar para el hospital. Control: positivas solo por caída sin el hospital como lugar de ocurrencia, hoy 6 137 de 6 296 (97.5 %), deben quedar en 0; se reporta la PR-AUC antes y después.
3. **Evaluar el modelo dentro de cada servicio, grupo de edad y decil de largo, y compararlo con el modelo de contexto sin texto** [evaluación]. Un modelo que no lee la nota llega a ROC-AUC 0.693 y 0.760. Control: ROC-AUC del modelo de texto mayor que el del modelo de contexto en cada estrato con 200 epicrisis o más en test, con un intervalo de confianza al 95 % por paciente para la diferencia que no incluya el cero.

En `logs/metrics_eda.txt` quedan registradas las demás acciones que salen del análisis: recalcular el valor predictivo positivo con la prevalencia de 27.6 %, reportar las métricas por época, periodo y subgrupo, enlazar con el catálogo las 135 filas de la tabla de códigos, limitar la familia CIE-9 de úlcera a los códigos 707.0x, no usar como predictores el número de diagnósticos ni la severidad APR-DRG, mantener la segunda etapa a nivel de naturaleza, tratar como faltante la estancia de las 11 hospitalizaciones con estancia negativa y no enmascarar códigos CIE. La PR-AUC, adoptada en la semana 3, sigue como métrica central.

---

## 🧪 Feature engineering (Semana 5 · rama `sprint2-feature-engineering`)

Las tablas y la figura de esta sección también están en la sección 7 del cuaderno [`notebooks/02_EDA_semana4.ipynb`](notebooks/02_EDA_semana4.ipynb), debajo del EDA.

Sigue la guía «Iteración guiada por EDA + Feature Engineering básico» de la semana 4. Hay un baseline y tres variantes; cada variante agrega **un solo bloque de atributos** respecto del baseline (diseño de ablación A, A+B, A+C, A+B+C). El modelo no cambia: es la misma regresión logística del baseline, sin ajuste de hiperparámetros.

### Configuraciones
| Config | Qué agrega al baseline | Tipo de feature engineering (guía) |
|---|---|---|
| **A** (baseline) | TF-IDF de palabras sueltas, 20 000 términos: el modelo de la semana 3 sin cambios | — |
| **A+B** | Bigramas de palabras, 20 000 términos (p. ej., *pressure ulcer*) | Creación y transformación del texto |
| **A+C** | 18 variables de la hospitalización y el largo de la nota | Dominio, transformación y codificación |
| **A+B+C** | Los dos bloques | Combinación |

### Features añadidas (bloque C) y sus transformaciones
| Grupo | Variables | Tabla de MIMIC-IV | Transformación (ajustada solo en train) |
|---|---|---|---|
| Paciente | edad, horas en emergencia, sexo, tipo de ingreso, procedencia, seguro | patients, admissions | edad: mediana y escalado; horas: log1p, winsorización p1–p99 y escalado; categóricas: one-hot |
| Servicio | servicio al ingreso, servicio al alta, n.º de servicios distintos, paso por servicio quirúrgico | services | conteo: log1p, winsorización y escalado; categóricas: one-hot; binaria |
| Hospitalización | estancia (días), n.º de traslados, n.º de unidades distintas, días en UCI, paso por UCI, destino al alta | admissions, transfers, icustays | conteos: log1p, winsorización y escalado; categórica: one-hot; binaria |
| Atención | n.º de medicamentos distintos prescritos, n.º de muestras para cultivo | prescriptions, microbiologyevents | log1p, winsorización y escalado |
| Nota | largo de la epicrisis | discharge | log1p, winsorización p1–p99, escalado y marca de nota atípica (> p99) |

- **Categóricas:** las categorías con menos de 50 casos en train se agrupan en una sola, y el faltante es una categoría propia.
- **Numéricas:** llevan además una columna que marca el faltante. Las horas en emergencia faltan en el 33.2 % de las notas, que son las de los pacientes que no pasaron por emergencia, y el destino al alta en el 12.5 %.
- **Servicio quirúrgico:** SURG, CSURG, NSURG, VSURG, TSURG, PSURG, ORTHO y TRAUM. La agrupación es un *criterio del autor* a partir del nombre del código.
- **Features que quedaron fuera a propósito:** el n.º de diagnósticos, la severidad APR-DRG y los procedimientos CIE, porque salen de la codificación de facturación (decisión del EDA de la semana 4). También el fallecimiento y el reingreso, porque son desenlaces y no predictores.
- **Ventana:** todas las variables cubren la hospitalización completa, igual que la epicrisis. Sirven para detectar el evento al alta, no para predecirlo durante la estancia.

### Validación y control de fuga
- **Split:** el mismo de las semanas 3 y 4. Train tiene 55 915 notas y test 14 085, separados por paciente.
- **Validación cruzada:** `StratifiedGroupKFold` de 5 folds dentro de train, estratificada por la etiqueta y agrupada por paciente, con semilla 42.
- **Cero fuga:**
  - Todas las transformaciones (TF-IDF, imputación, log1p, winsorización, escalado y one-hot) están dentro de un `sklearn.pipeline` y se ajustan solo con la parte de entrenamiento de cada fold.
  - El script comprueba con una aserción que ningún paciente esté en dos partes: ni entre los folds ni entre train y test.
  - El test se usó **una sola vez**, al final; la elección de la configuración se hizo solo con la validación cruzada.
- **Control:** la configuración A medida en test reproduce la logística de la semana 3 (PR-AUC 0.8787, diferencia 0.0000).

### Resultados
**Validación cruzada** (media ± desviación estándar de 5 folds). La métrica principal es la PR-AUC. El F1 y el recall son de la clase positiva con umbral 0.5. El tiempo es el de entrenamiento por fold.

| Config | **PR-AUC** | Diferencia con A (folds mejores) | F1 (+) | Recall | ROC-AUC | Atributos | Tiempo (s) |
|---|---|---|---|---|---|---|---|
| A (baseline) | 0.8667 ± 0.0035 | — | 0.7806 ± 0.0062 | 0.7585 ± 0.0101 | 0.8506 ± 0.0017 | 20 000 | 141 |
| A+B | 0.8688 ± 0.0034 | +0.0021 ± 0.0006 (5/5) | 0.7824 ± 0.0053 | 0.7618 ± 0.0082 | 0.8522 ± 0.0021 | 40 000 | 287 |
| A+C | 0.8714 ± 0.0021 | +0.0047 ± 0.0016 (5/5) | 0.7828 ± 0.0048 | 0.7621 ± 0.0091 | 0.8549 ± 0.0017 | 20 092 | 89 |
| **A+B+C** | **0.8732 ± 0.0025** | **+0.0065 ± 0.0017 (5/5)** | 0.7844 ± 0.0058 | 0.7651 ± 0.0092 | 0.8562 ± 0.0021 | 40 092 | 240 |

**Test** (una sola medición). El intervalo de confianza al 95 % de la PR-AUC se obtuvo remuestreando pacientes 200 veces. El valor predictivo positivo está calculado con la prevalencia real de las hospitalizaciones con epicrisis (27.59 %, EDA de la semana 4).

| Config | **PR-AUC** | IC 95 % | F1 (+) | Recall | ROC-AUC | VPP real |
|---|---|---|---|---|---|---|
| A (baseline) | 0.8787 | 0.8709–0.8861 | 0.7911 | 0.7712 | 0.8637 | 0.5873 |
| A+B | 0.8798 | 0.8719–0.8869 | 0.7933 | 0.7736 | 0.8646 | 0.5904 |
| A+C | 0.8822 | 0.8747–0.8892 | 0.7946 | 0.7736 | 0.8676 | 0.5946 |
| **A+B+C** | **0.8830** | 0.8754–0.8905 | 0.7934 | 0.7754 | 0.8681 | 0.5873 |

![Curva precisión-sensibilidad y PR-AUC por fold](reportes/figuras/fig_fe_pr.png)

En el gráfico de la izquierda, el eje x es la sensibilidad y el eje y la precisión de cada configuración, calculadas con las predicciones de validación cruzada: cada nota se predice con el modelo del fold en el que no participó. Más arriba es mejor, y la línea punteada es la proporción de positivas de train (0.539). En el de la derecha, el eje x son las cuatro configuraciones y el eje y la PR-AUC de cada fold (puntos), con su media y su desviación estándar.

Las cuatro curvas casi se superponen: la diferencia entre configuraciones es pequeña frente a la distancia que las separa del piso de 0.539. El orden, en cambio, es consistente: las tres variantes superan al baseline en los 5 folds, y A+B+C es la mejor de las cuatro en los 5 folds. Su mejora (+0.0065) es casi cuatro veces su propia variabilidad entre folds (± 0.0017). En test se mantiene el mismo orden (0.8787 → 0.8830), aunque los intervalos de las cuatro configuraciones se solapan.

El feature engineering mejora al baseline de forma pequeña pero sistemática. El bloque de dominio aporta más que los bigramas (+0.0047 frente a +0.0021), y juntos aportan casi lo mismo que la suma de los dos por separado (+0.0065 frente a +0.0067). Ninguna variante cambia el orden de magnitud del resultado.

### ¿Qué feature aportó más?
Se entrenaron modelos **sin texto**, sumando un grupo de variables de dominio a la vez (validación cruzada, PR-AUC):

| Grupos | PR-AUC sin texto | Aporte del grupo |
|---|---|---|
| Paciente | 0.6552 ± 0.0067 | — |
| + Servicio | 0.7127 ± 0.0066 | +0.0575 |
| + Hospitalización | 0.7684 ± 0.0032 | +0.0557 |
| + Atención | 0.7767 ± 0.0037 | +0.0083 |
| + Nota (largo) | 0.7771 ± 0.0040 | +0.0004 |

La tabla muestra cuánto se puede detectar el evento sin leer la nota y cuánto agrega cada grupo, en el orden en que se suman. El servicio y el paso por el hospital aportan casi todo (+0.0575 y +0.0557). El largo de la nota ya no agrega nada (+0.0004) una vez que se conocen la estancia y los traslados, que es lo que anticipaba el EDA: el largo se mueve con la estancia (Spearman 0.468). Aun así, el dominio solo llega a 0.777, frente a 0.867 del texto solo, así que la mayor parte de la señal está en la nota. En el modelo A+C, la mayoría de los coeficientes de mayor peso son categorías de servicio: obstetricia (OBS) baja la probabilidad de evento y cirugía plástica (PSURG) la sube. Como los coeficientes de un one-hot se leen frente a las demás categorías, los tomo solo como orientación (`logs/metrics_fe.txt`).

El dominio aporta información que el texto no tiene completa: qué servicio atendió al paciente y cómo fue su paso por el hospital. Es la misma «mezcla de casos» que advirtió el EDA de la semana 4, así que parte de la mejora puede venir de reconocer el *tipo de paciente* y no el evento; eso hay que verificarlo antes de adoptar el bloque de forma definitiva.

### Decisión y siguiente sprint
- **Se adopta A+B+C** como nueva referencia del Sprint 2. Es la regla fijada antes de correr: la mayor PR-AUC media en validación cruzada. Mejora en los 5 folds, aunque cuesta 1.7 veces más tiempo de entrenamiento que el baseline. Si el costo importa, A+C conserva el 72 % de la mejora (0.0047 de 0.0065) con el menor tiempo.
- **Falta validar** que el bloque de dominio no sea un atajo por tipo de paciente. Se hará con la decisión 3 del EDA: comparar el modelo dentro de cada servicio, grupo de edad y decil de largo.
- **Próximo experimento (un solo cambio):** depurar la clase negativa (decisión 1 del EDA). Hay que excluir las hospitalizaciones con códigos de causa explícita que no están en la tabla de la etiqueta, y medir la PR-AUC de A+B+C antes y después. El riesgo a controlar es que, al cambiar el corpus, el test cambia, así que la comparación se hace con los mismos pacientes.
- **Ajuste ligero pendiente:** el parámetro `C` de la regresión logística en A+B+C, con tres valores como máximo (guía de la semana 4).

Las cifras de esta sección salen de [`logs/metrics_fe.txt`](logs/metrics_fe.txt), [`reportes/fe_resultados.json`](reportes/fe_resultados.json) y [`reportes/fe_folds.csv`](reportes/fe_folds.csv). La firma de los datos de train (media, p50 y p90 de cada variable numérica) está en `fe_resultados.json`.

---

## 🧹 Variantes de los datos y diagnósticos (Semana 6 · cierre del Sprint 2)

Con la configuración A+B+C de la semana 5 fija, esta semana el cambio está en **los datos**, no en el modelo. El EDA de la semana 4 dejó dos
dudas sobre la etiqueta débil: negativas que tienen códigos de causa explícita que no están en la tabla de la etiqueta, y positivas que lo son
solo por una caída o una úlcera cuyo código no asegura que haya ocurrido en la hospitalización. Probé si limpiar esas filas del
entrenamiento mejora la detección.

### Las tres versiones de los datos
| Variante | Qué filas se quitan del entrenamiento | Train | Test |
|---|---|---|---|
| D0 · datos actuales | ninguna (baseline de esta semana: A+B+C de la semana 5) | 0 | 0 |
| D1 · sin negativas dudosas | negativas con un código de las familias de causa explícita (T80–T88, Y63, Y65, Y83, Y84, W00–W19, L89) o de efecto adverso de medicamento (T36–T50 con 5 en el sexto carácter) que no está en la tabla de la etiqueta; en CIE-9, con un código de las cinco familias | 617 | 188 |
| D2 · sin negativas ni positivas dudosas | lo de D1 y además las positivas cuya única evidencia es una caída sin el hospital como lugar de ocurrencia (en CIE-10, sin Y92.23; en CIE-9 no hay código de lugar para el hospital) o una úlcera CIE-9 (707.x) sin código de úlcera por presión (707.0x) | 6 917 | 1 764 |

De las 6 300 positivas dudosas de train, 4 930 son caídas sin lugar hospitalario y
1 370 úlceras sin código de presión. Las marcas se calculan en [`src/variantes_datos.py`](src/variantes_datos.py).

### Cómo se comparó
- **Mismo modelo y protocolo que la semana 5:** A+B+C, `StratifiedGroupKFold` de 5 folds por paciente (un fold es cada una de las 5 partes
  en que se divide el train: el modelo se entrena con 4 y se evalúa con la que queda, cinco veces, y un paciente nunca está en dos partes),
  semilla 42, todo dentro del `pipeline`.
- **Las variantes solo cambian las filas con que se entrena.** Si cada variante se evaluara con sus propias filas, compararía casos distintos.
  Por eso las tres se evalúan sobre **las mismas filas**: las de validación (y de test) que ninguna variante quita, con la etiqueta original.
  En train son 48 998 filas y en test 12 321.
- **Criterio de adopción** (guía de la semana 6): mejora consistente de la métrica central. Lo apliqué como la mayor PR-AUC media en validación
  cruzada, revisando además en cuántos folds la variante supera a D0.
- El test se usó una sola vez, al final.

### Resultados
**Validación cruzada** (media ± desviación estándar de 5 folds, sobre las mismas filas). La última columna es la PR-AUC con todas las filas y la etiqueta original.

| Variante | Filas de entrenamiento por fold | **PR-AUC** | Diferencia con D0 (folds mejores) | ROC-AUC | F1 (+) | Brier | PR-AUC con todas las filas |
|---|---|---|---|---|---|---|---|
| D0 · datos actuales | 44 732 | 0.8431 ± 0.0028 | — | 0.8480 | 0.7544 | 0.1588 | 0.8732 |
| D1 · sin negativas dudosas | 44 238 | 0.8440 ± 0.0029 | +0.0009 ± 0.0004 (5/5) | 0.8486 | 0.7563 | 0.1586 | 0.8731 |
| **D2 · sin negativas ni positivas dudosas** | 39 198 | **0.8534 ± 0.0041** | +0.0103 ± 0.0023 (5/5) | 0.8582 | 0.7677 | 0.1533 | 0.8477 |

**Test** (una sola medición; IC 95 % remuestreando pacientes; VPP con la prevalencia real de 27.6 %).

| Variante | **PR-AUC** | IC 95 % | F1 (+) | VPP real | PR-AUC con todas las filas |
|---|---|---|---|---|---|
| D0 · datos actuales | 0.8562 | 0.8475–0.8651 | 0.7631 | 0.5890 | 0.8830 |
| D1 · sin negativas dudosas | 0.8575 | 0.8487–0.8662 | 0.7656 | 0.5901 | 0.8828 |
| **D2 · sin negativas ni positivas dudosas** | **0.8671** | 0.8589–0.8749 | 0.7779 | 0.5989 | 0.8580 |

![PR-AUC por fold y diferencia con D0](reportes/figuras/fig_datos_folds.png)

La mejora de D2 aparece en los 5 folds, entre +0.0079 y +0.0136, y la más chica es casi el triple de lo que varía D0 de un fold a
otro. Casi toda viene de quitar las positivas dudosas: D1, que solo quita las negativas, sube apenas +0.0009. Mi lectura es que el
ruido de la etiqueta está sobre todo en las positivas, y que con ellas el modelo aprendía a llamar evento a caídas y úlceras que no se puede
asegurar que hayan ocurrido en la hospitalización. En test D2 también queda arriba (0.8671 frente a
0.8562), pero los intervalos se solapan, así que la decisión se apoya en la comparación por fold.

Con todas las filas y la etiqueta original, en cambio, D2 queda por debajo de D0 en los 5 folds (0.8477 frente a 0.8732 en validación
cruzada; 0.8580 frente a 0.8830 en test). Mi lectura es que deja de marcar como evento justo las caídas y úlceras que la etiqueta original
cuenta como positivas. Elegir D2 supone aceptar que esas positivas no son eventos de la atención: es un criterio mío que sale del EDA, no algo
que el experimento demuestre. Además, D2 deja fuera del entrenamiento casi todas las positivas que lo son solo por una caída (en todo el corpus
quedan 159 de 6 296), así que con estos datos no se puede medir si el modelo reconoce las caídas intrahospitalarias.

### Diagnósticos del modelo (D2)
| Grupo de atributos | Caída de la PR-AUC al barajarlo | En el top 5 |
|---|---|---|
| palabras del texto | 0.1259 | 5/5 |
| bigramas del texto | 0.0333 | 5/5 |
| estancia (días) | 0.0136 | 5/5 |
| servicio al ingreso | 0.0061 | 5/5 |
| largo de la nota | 0.0053 | 4/5 |

![Curva de aprendizaje y calibración](reportes/figuras/fig_datos_diagnosticos.png)

![Importancia por permutación](reportes/figuras/fig_datos_importancia.png)

- **Importancia por permutación:** el texto es lo que más pesa, y los tres primeros grupos van en el mismo orden en los 5 folds. Entre las variables
  de la hospitalización pesan la estancia y el servicio, lo que deja la duda de si el modelo reconoce en parte el *tipo de paciente*; se
  revisará con la evaluación por subgrupo.
- **Curva de aprendizaje (fold 1):** train 0.9351 y validación 0.8567 con todas las filas,
  una brecha de 0.078; la validación todavía sube en el último tramo (+0.0039), así que más datos ayudarían y conviene ajustar `C`.
- **Calibración:** las probabilidades siguen la diagonal en el corpus del estudio (Brier 0.1588 con D0 y 0.1533
  con D2). Con la prevalencia real, de cada 10 alertas de D2 unas 6 serían eventos
  (VPP 0.58 en validación cruzada, en las epicrisis sin etiqueta dudosa); para usar la probabilidad como riesgo hay que recalibrar.
- **Colinealidad y coherencia:** VIF máximo 3.05 (número de unidades distintas por las que pasó el paciente), sin colinealidad preocupante. Los tipos y rangos son los
  esperados; solo la categoría DENT del servicio al alta aparece en test sin estar en train, y el modelo la trata como infrecuente.

### Qué significan esos decimales en eventos adversos
Para traducir la PR-AUC a eventos, apliqué la sensibilidad y la especificidad medidas en test (umbral 0.5) a 10 000 hospitalizaciones con
epicrisis con la prevalencia real de 27.6 %: 2 759 con evento según los códigos y 7 241 sin evento.

| Modelo · epicrisis evaluadas | PR-AUC en test | Sensibilidad | Especificidad | Eventos detectados (VP) | Eventos que se escapan (FN) | Falsas alarmas (FP) | VPP: de cada 100 alertas, con evento |
|---|---|---|---|---|---|---|---|
| A, baseline de la semana 3 · todas | 0.8787 | 77.1 % | 79.3 % | 2 128 | 631 | 1 495 | 59 |
| A+B+C (= D0), semana 5 · todas | 0.8830 | 77.5 % | 79.2 % | 2 139 | 620 | 1 503 | 59 |
| D0 (= A+B+C) · sin etiqueta dudosa | 0.8562 | 74.7 % | 80.1 % | 2 061 | 698 | 1 438 | 59 |
| D2 · sin etiqueta dudosa | 0.8671 | 76.9 % | 80.4 % | 2 121 | 638 | 1 421 | 60 |
| D2 · todas, etiqueta original | 0.8580 | 71.9 % | 79.5 % | 1 983 | 776 | 1 484 | 57 |

El feature engineering (+0.0043 de PR-AUC) suma 11 eventos detectados por cada 10 000 hospitalizaciones, con 8 falsas alarmas más: casi
nada. La limpieza de los datos (+0.0109 en las epicrisis sin etiqueta dudosa) suma 60 eventos detectados y quita 17 falsas alarmas, pero esa
cuenta supone que todos los eventos son como los de las epicrisis comparadas, y la prevalencia de 27.6 % incluye las positivas dudosas (una de
cada cinco positivas del corpus, 20.9 %). Con todas las epicrisis y la etiqueta original, D2 detecta 156 eventos codificados menos (1 983
frente a 2 139) y da 19 falsas alarmas menos: los que deja de marcar son, por diseño, los que se quitaron del entrenamiento por dudosos. Por
eso la mejora no se extrapola a toda la base. Los «eventos» son los que marcan los códigos CIE, no una revisión clínica de cada nota.

### Decisión y siguiente sprint
- **Se adopta D2 con A+B+C** como referencia al cierre del Sprint 2.
- **Sprint 3, primer experimento:** evaluar el modelo por servicio, grupo de edad y decil de largo, frente al modelo de contexto sin texto.
- **Ajuste ligero:** el parámetro `C` con pocos valores y la recalibración de las probabilidades a la prevalencia real.

Para reproducir: `python src/experimentos_datos.py` (las figuras se pueden redibujar sin entrenar con `python src/figuras_datos.py`). Las cifras
salen de [`logs/metrics_datos.txt`](logs/metrics_datos.txt), [`reportes/datos_resultados.json`](reportes/datos_resultados.json) y
[`reportes/datos_folds.csv`](reportes/datos_folds.csv).

---

## 🎛️ Semana 7 · Sprint 3: búsqueda de hiperparámetros

Las tablas y las figuras de esta sección también están en el cuaderno [`notebooks/04_sprint3_semana7_hiperparametros.ipynb`](notebooks/04_sprint3_semana7_hiperparametros.ipynb), el cual lee los resultados sin volver a entrenar. El cuaderno [`notebooks/06_sprint3_semana7_completo.ipynb`](notebooks/06_sprint3_semana7_completo.ipynb) reúne en un solo documento ejecutado todo el trabajo de la semana 7, es decir, la búsqueda de hiperparámetros, la importancia de variables, la equivalencia validada y la variante D3.

Con el modelo y los datos de la semana 6 fijos (D2 con A+B+C), esta semana se buscaron sus hiperparámetros (valores que se fijan antes de entrenar y que el modelo no aprende de los datos). Se compararon dos métodos con el mismo presupuesto, es decir, la búsqueda aleatoria, que sortea cada ensayo de forma independiente, y la bayesiana, que elige cada ensayo a partir de los resultados de los anteriores. Bergstra y Bengio (2012) proponen la búsqueda aleatoria como punto de comparación de los métodos que aprenden de los ensayos previos, que es el uso que se le da aquí.

La búsqueda bayesiana usa el estimador TPE (*Tree-structured Parzen Estimator*) multivariado de Optuna, que es la opción por defecto de Optuna 5.0.0 cuando hay un solo objetivo. La documentación de Optuna remite, entre otros, a Bergstra et al. (2011) y, para la variante multivariada, a Falkner et al. (2018).

### Diseño, fijado antes de correr
El diseño, el presupuesto y la regla se escribieron en [`config/config.yaml`](config/config.yaml) (sección `hiperparametros`) antes de ejecutar la búsqueda. Como ese archivo no tiene un *commit* anterior a la corrida, la única prueba del prerregistro es [`logs/experimentos_hp_20261028_081924.log`](logs/experimentos_hp_20261028_081924.log), escrito antes del primer ensayo con el espacio de búsqueda, la regla y un presupuesto inicial de 18 ensayos por método.

- Modelo y datos: A+B+C sin cambios de diseño, entrenado con las filas de la variante D2, igual que en `src/experimentos_datos.py`. Cada configuración se evalúa en las epicrisis de validación sin etiqueta dudosa, las mismas con las que se eligió D2.
- Búsqueda solo en *train*: `StratifiedGroupKFold` de 3 *folds* (partes en que se divide el *train* para entrenar con las demás y evaluar con la que queda) por paciente y semilla 42. La mejor configuración se confirma frente a la actual con los 5 *folds* del proyecto, y el *test* se usa una sola vez, al final, para esas dos configuraciones.
- Métrica: PR-AUC media de los *folds*, y se registran también la ROC-AUC y el tiempo de cada ensayo.
- Presupuesto: 15 ensayos por método, con Optuna 5.0.0 y semilla 42 (`RandomSampler` y `TPESampler` multivariado). La bayesiana empieza con 5 ensayos al azar que, por la misma semilla, coinciden con los 5 primeros de la aleatoria, y se evaluaron una sola vez.
- Cambio de presupuesto: se fijó primero en 18 ensayos por método y se redujo a 15 antes de iniciar la búsqueda, por una estimación previa de que los ensayos con C alto tardarían varios minutos. Esa estimación no quedó registrada, y los dos valores constan en los registros de `logs/`.
- TPE multivariado: la corrida no fijó `multivariate`, de modo que usó el valor por defecto de Optuna 5.0.0, que con un solo objetivo es `True`. Después de la corrida ese valor se hizo explícito en el script y en `config/config.yaml`, y el cuaderno verifica que la secuencia de los 15 ensayos bayesianos es idéntica a la registrada.
- Regla de decisión: la configuración ajustada reemplaza a la actual solo si mejora la PR-AUC de la validación cruzada de 5 *folds* en al menos 4 de ellos y si la mejora media supera una desviación estándar de las diferencias por *fold*. Si no, se mantiene la actual, y la candidata es una sola, la de mayor PR-AUC media entre los dos métodos.
- Revisión ciega en curso: el lote de la revisión ciega de HE2 y HE3 ya se generó con la configuración actual (D2, A+B+C, corte de probabilidad 0.5). Si la regla adoptara otra configuración, el lote no se regenera y HE2 y HE3 se refieren a la configuración con la que se muestreó.

Tabla 1. Espacio de búsqueda

| Hiperparámetro | Qué controla | Valores probados | Actual |
|---|---|---|---|
| `C` | inverso de la fuerza de la regularización de la regresión logística | log-uniforme entre 0.001 y 100 | 1 |
| `max_features` de A | máximo de palabras | 10 000, 20 000, 40 000 y 60 000 | 20 000 |
| `min_df` de A | mínimo de epicrisis en las que aparece una palabra | 2, 3 y 5 | 3 |
| `max_features` de B | máximo de bigramas | 10 000, 20 000 y 40 000 | 20 000 |
| `min_df` de B | mínimo de epicrisis en las que aparece un bigrama | 2, 3 y 5 | 3 |
| `class_weight` | peso de las clases | *balanced* o sin pesos | *balanced* |
| `sublinear_tf` | contar las repeticiones como 1 + log(frecuencia), en A y en B | sí o no | sí |

Fuente: elaboración propia a partir de `config/config.yaml`. El valor de 60 000 palabras es el del modelo de la tesis (`baseline.referencia_fase9` en el mismo archivo).

Para que cada ensayo tarde minutos y no horas, en cada partición las palabras y los bigramas se cuentan una sola vez y se guardan en una caché fuera de git. Cada ensayo elige el vocabulario con la misma regla de scikit-learn y aplica la ponderación TF-IDF, con matrices idénticas a las del *pipeline* de `src/features.py`. El control de esa equivalencia se ejecuta con `--prueba`, y su registro ([`logs/experimentos_hp_prueba_20261028_104516.log`](logs/experimentos_hp_prueba_20261028_104516.log)) muestra una diferencia máxima de probabilidad de 0 con una muestra de 4 000 epicrisis de *train*.

### Control de reproducción
La configuración actual reproduce la PR-AUC de D2 de la semana 6 en los 5 *folds*, sin diferencias hasta el sexto decimal (diferencia máxima 0.000000). En *test* obtiene 0.8671 en las epicrisis sin etiqueta dudosa y 0.8580 con todas, iguales a las de la semana 6.

### Resultados de la búsqueda
Se registraron 30 ensayos, que corresponden a 25 configuraciones distintas. La Tabla 2 compara la configuración actual con la mejor de cada método en la validación cruzada de 3 *folds* (media ± desviación estándar).

Tabla 2. Mejor configuración de cada método frente a la actual (validación cruzada de 3 *folds*)

| Configuración | Hiperparámetros | PR-AUC | Diferencia con la actual |
|---|---|---|---|
| Actual (referencia) | C 1 · A 20 000/3 · B 20 000/3 · balanced · sublinear_tf sí | 0.8498 ± 0.0009 | referencia |
| Mejor aleatoria (ensayo 4) | C 0.976 · A 10 000/3 · B 10 000/5 · sin pesos · sublinear_tf sí | 0.8471 ± 0.0014 | -0.0027 |
| Mejor bayesiana (ensayo 14, candidata) | C 2.32 · A 10 000/3 · B 10 000/2 · sin pesos · sublinear_tf no | 0.8480 ± 0.0024 | -0.0018 |

Fuente: elaboración propia a partir de [`reportes/hp_resultados.json`](reportes/hp_resultados.json) y [`reportes/hp_ensayos.csv`](reportes/hp_ensayos.csv).

Como se aprecia en la Tabla 2, ninguno de los 30 ensayos superó a la configuración actual en los mismos 3 *folds*. La mejor configuración de la búsqueda, el ensayo 14 de la bayesiana, quedó 0.0018 por debajo de ella y usa la mitad del vocabulario (10 000 palabras y 10 000 bigramas).

Figura 1. Mejor resultado acumulado y resultado de cada ensayo, por método

![Mejor resultado acumulado y resultado de cada ensayo](reportes/figuras/fig_hp_busqueda.png)

Fuente: elaboración propia a partir de [`reportes/hp_ensayos.csv`](reportes/hp_ensayos.csv).

En el gráfico izquierdo de la Figura 1, el eje x es el número de ensayo de cada método y el eje y la mejor PR-AUC obtenida hasta ese ensayo; en el derecho, el eje y es la PR-AUC de cada ensayo. Después de los 5 ensayos compartidos, la mediana de la bayesiana fue 0.8364 y la de la aleatoria 0.8062. Esa diferencia es coherente con que el TPE propuso C de al menos 0.1 en 9 de sus 10 ensayos propios, frente a 4 de 10 de la aleatoria, y evitó así la zona de C pequeño donde la PR-AUC cae. En esta corrida y con una sola semilla, la bayesiana aprovechó mejor el presupuesto, aunque su mejor resultado superó al de la aleatoria en solo 0.0009.

Figura 2. Efecto de cada hiperparámetro en la PR-AUC de la búsqueda

![Efecto de cada hiperparámetro](reportes/figuras/fig_hp_parametros.png)

Fuente: elaboración propia a partir de [`reportes/hp_ensayos.csv`](reportes/hp_ensayos.csv).

En el panel a) de la Figura 2, el eje x es C en escala logarítmica y el eje y la PR-AUC de cada configuración; en los paneles b) a g), el eje x son los valores de cada hiperparámetro. La mediana de la PR-AUC pasa de 0.7651 con C hasta 0.01 a 0.8471 con C entre 0.3 y 3, y vuelve a bajar a 0.8268 con C mayor que 3. Los demás hiperparámetros separan bastante menos las medianas, y esas diferencias reflejan en parte los valores de C con los que coincidieron en cada ensayo. La configuración actual, con C de 1, ya está en el tramo de C con la PR-AUC más alta, lo cual es coherente con que la búsqueda no la haya superado.

### Confirmación con los 5 *folds* y regla
Tabla 3. PR-AUC por *fold* de la configuración actual y de la candidata (validación cruzada de 5 *folds*)

| *Fold* | Actual | Candidata | Diferencia |
|---|---|---|---|
| 1 | 0.8567 | 0.8567 | -0.00003 |
| 2 | 0.8527 | 0.8513 | -0.0014 |
| 3 | 0.8467 | 0.8435 | -0.0032 |
| 4 | 0.8542 | 0.8521 | -0.0021 |
| 5 | 0.8566 | 0.8562 | -0.0005 |
| Media | 0.8534 | 0.8519 | -0.0014 ± 0.0013 |

Fuente: elaboración propia a partir de [`reportes/hp_resultados.json`](reportes/hp_resultados.json).

Figura 3. Confirmación con los 5 *folds* del proyecto

![Confirmación con los 5 folds](reportes/figuras/fig_hp_folds.png)

Fuente: elaboración propia a partir de [`reportes/hp_resultados.json`](reportes/hp_resultados.json).

Como se aprecia en la Tabla 3 y en la Figura 3, la candidata no superó a la configuración actual en ninguno de los 5 *folds*, con una diferencia media de -0.0014 y una desviación estándar de 0.0013. La mayor caída se dio en el *fold* 3 (-0.0032). Por consiguiente, no se cumple ninguna de las dos condiciones de la regla y se mantiene la configuración actual. La ROC-AUC media también fue menor con la candidata (0.8550 frente a 0.8582).

### *Test* (una sola medición)
Tabla 4. Medición única en *test* de la configuración actual y de la candidata

| Configuración | PR-AUC sin etiqueta dudosa | IC 95 % | PR-AUC con todas las epicrisis | ROC-AUC | Sensibilidad | Especificidad |
|---|---|---|---|---|---|---|
| Actual | 0.8671 | 0.8589–0.8749 | 0.8580 | 0.8706 | 0.7689 | 0.8038 |
| Candidata | 0.8645 | 0.8567–0.8719 | 0.8555 | 0.8666 | 0.7629 | 0.8035 |

Fuente: elaboración propia a partir de [`reportes/hp_resultados.json`](reportes/hp_resultados.json).

Como se aprecia en la Tabla 4, el *test* repite el orden de la validación cruzada, aunque los intervalos de confianza (remuestreando pacientes 200 veces) se solapan. Por ello, la decisión se apoya en la comparación por *fold*.

### Qué significan esos decimales en eventos adversos
Igual que en la semana 6, se aplicaron la sensibilidad y la especificidad de *test* (umbral 0.5) a 10 000 hospitalizaciones con epicrisis y la prevalencia real de 27.6 %, es decir, 2 759 con evento según los códigos.

Tabla 5. Eventos por cada 10 000 hospitalizaciones con epicrisis

| Configuración · epicrisis evaluadas | Eventos detectados (VP) | Eventos que se escapan (FN) | Falsas alarmas (FP) | De cada 100 alertas, con evento |
|---|---|---|---|---|
| Actual · sin etiqueta dudosa | 2 121 | 638 | 1 421 | 60 |
| Candidata · sin etiqueta dudosa | 2 105 | 654 | 1 423 | 60 |
| Actual · todas, etiqueta original | 1 983 | 776 | 1 484 | 57 |
| Candidata · todas, etiqueta original | 1 967 | 792 | 1 484 | 57 |

Fuente: elaboración propia a partir de [`reportes/hp_resultados.json`](reportes/hp_resultados.json).

Como se aprecia en la Tabla 5, la candidata detectaría 16 eventos menos por cada 10 000 hospitalizaciones, con 2 falsas alarmas más en las epicrisis sin etiqueta dudosa. El cálculo supone que las tasas de *test* valen para toda la base y que los eventos son los que marcan los códigos CIE, no una revisión clínica. Además, la diferencia está dentro de los intervalos de confianza, así que se toma solo como orden de magnitud.

### Tiempo de cómputo
El cómputo total fue de 110.3 minutos (1.8 horas en CPU). De ese total, 20.3 minutos fueron para contar palabras y bigramas en las 9 particiones (corrida previa con `--solo-conteos`) y 73.2 para la búsqueda. La confirmación tomó 13.3 minutos y el *test* 3.5, y los ensayos con C alto fueron los más lentos (hasta 8.5 minutos por ensayo).

### Decisión y siguiente paso
- Se mantiene la configuración actual, es decir, D2 con A+B+C, C 1 · A 20 000/3 · B 20 000/3 · balanced · sublinear_tf sí. Ninguna de las 25 configuraciones la superó en la búsqueda, y la candidata quedó por debajo en los 5 *folds* de la confirmación. La configuración actual ya se encuentra en la zona de mejor desempeño del espacio explorado.
- Aleatoria frente a bayesiana: en esta corrida y con una sola semilla, la bayesiana concentró mejor sus ensayos, pero su mejor resultado apenas superó al de la aleatoria (+0.0009). Con una sola repetición no se puede afirmar que un método sea mejor que el otro.
- Revisión ciega: como se mantiene la configuración actual, HE2 y HE3 se refieren a la misma configuración con la que se generó el lote.
- Siguiente experimento del Sprint 3: evaluar el modelo por servicio, grupo de edad y decil de largo frente al modelo de contexto, y recalibrar las probabilidades a la prevalencia real.

### Cómo reproducir la semana 7
- Requisitos: un archivo `.env` con las variables de `.env.example`, porque `cargar_config` (`src/utils.py`, líneas 27 a 31) se detiene si falta alguna. También se necesitan `data/processed/dataset.parquet`, las cachés `data/interim/dominio_hadm.parquet` y `data/interim/variantes_datos.parquet`, y `reportes/eda_resumen.json`, `reportes/datos_folds.csv` y `reportes/datos_resultados.json`. Si las dos cachés no existen, el script las rehace con `src/variables_dominio.py` y `src/variantes_datos.py`, que leen las tablas de MIMIC-IV de las rutas del `.env` y las etiquetas que deja la ingesta en `data/interim/`.
- Comandos de la corrida del 28-10-2026: primero `python src/experimentos_hp.py --solo-conteos`, que arma la caché de conteos, y después `python src/experimentos_hp.py`, que hace la búsqueda, la confirmación y el *test*. Un solo `python src/experimentos_hp.py` hace todo.
- Caché: el script guarda en `data/interim/cache_hp/`, fuera de git, los conteos y los resultados de cada evaluación, y una nueva corrida los reutiliza. Para repetir todo desde cero se borra esa carpeta.
- Control y figuras: `python src/experimentos_hp.py --prueba` corre una versión corta con el control de equivalencia y escribe sus salidas en `data/interim/prueba_hp/`. Las figuras se redibujan sin entrenar con `python src/figuras_hp.py`.
- Las cifras de esta sección salen de [`logs/metrics_hp.txt`](logs/metrics_hp.txt), [`reportes/hp_resultados.json`](reportes/hp_resultados.json) y [`reportes/hp_ensayos.csv`](reportes/hp_ensayos.csv).

Referencias: Bergstra, J. y Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281-305. Bergstra, J., Bardenet, R., Bengio, Y. y Kégl, B. (2011). Algorithms for hyper-parameter optimization. *Advances in Neural Information Processing Systems 24*. Falkner, S., Klein, A. y Hutter, F. (2018). BOHB: Robust and efficient hyperparameter optimization at scale. *ICML 2018*, PMLR 80. Las demás referencias están en el cuaderno.

### Importancia de variables (rama `sprint3-importancia-variables`)

El análisis completo está en el cuaderno [`notebooks/05_sprint3_semana7_importancia_variables.ipynb`](notebooks/05_sprint3_semana7_importancia_variables.ipynb). Se analizó el modelo vigente, es decir, D2 con A+B+C y la configuración que confirmó la búsqueda de hiperparámetros (C 1, 20 000 palabras y 20 000 bigramas con `min_df` de 3, *balanced* y `sublinear_tf`).

- Partición: solo los 5 *folds* del proyecto dentro de *train*, separados por paciente. No se usó el *test*, con el fin de no gastarlo y de no anticipar HE1.
- Sin estratos: no se calculó ninguna importancia ni ningún desempeño por servicio, edad o largo de la nota, comparación que corresponde a HE1 y se reserva para otro momento.
- Métodos: permutación por bloque (A, B y C, cada uno permutado en conjunto, 30 veces por *fold*), permutación de cada variable de contexto (con sus columnas *one-hot* juntas) y coeficientes de la regresión, con su estabilidad entre *folds*.
- Filtro de privacidad: se aplica antes de mostrar o guardar un término. Por criterio del autor, exige solo letras (sin dígitos ni el marcador ___), al menos 100 pacientes de *train* y ninguna palabra con mayúscula inicial en más del 50 % de sus apariciones. Además, exige el 1 % de las epicrisis de *train*, precedente del EDA de la semana 4 (`src/eda_texto.py`, línea 21, `MIN_DF = 0.01`).
- Control: en los 5 *folds*, la caché de conteos de la búsqueda de hiperparámetros dio matrices idénticas a las del *pipeline* de `src/features.py`, y la PR-AUC de cada *fold* reprodujo la de la semana 6 (diferencia máxima 0.000000).

Tabla 6. Caída de la PR-AUC al permutar cada bloque (media ± desviación estándar de 5 *folds*)

| Bloque | Caída de la PR-AUC | Por *fold* |
|---|---|---|
| A · palabras | 0.1274 ± 0.0028 | 0.1280, 0.1286, 0.1231, 0.1306, 0.1268 |
| B · bigramas | 0.0331 ± 0.0013 | 0.0336, 0.0310, 0.0332, 0.0346, 0.0330 |
| C · contexto | 0.1106 ± 0.0034 | 0.1106, 0.1148, 0.1075, 0.1070, 0.1133 |
| A+B · texto completo | 0.2349 ± 0.0046 | 0.2349, 0.2334, 0.2303, 0.2426, 0.2333 |

Fuente: elaboración propia a partir de [`reportes/importancia_resultados.json`](reportes/importancia_resultados.json).

Figura 4. Importancia por bloque y comparación con las semanas 5 y 6

![Importancia por bloque](reportes/figuras/fig_imp_bloques.png)

Fuente: elaboración propia a partir de [`reportes/importancia_resultados.json`](reportes/importancia_resultados.json).

Como se aprecia en la Tabla 6 y en la Figura 4, el bloque de mayor peso es el de las palabras (0.1274), seguido del contexto (0.1106) y de los bigramas (0.0331), en ese orden en los 5 *folds*. Al permutar juntas las palabras y los bigramas la caída es 0.2349, mayor que la suma de las dos por separado (0.1605). A criterio del autor, esto es coherente con que ambos bloques compartan información, aunque no lo demuestra. La permutación de esta semana coincide con la de la semana 6 (0.1259 y 0.0333). En cambio, la ablación de la semana 5, que reentrena sin el bloque, da caídas mucho menores (0.0018 para B y 0.0044 para C). La ablación mide cuánto pierde un modelo reentrenado sin el bloque, y no cuánto se apoya en él el modelo ya entrenado.

Tabla 7. Las seis variables de contexto de mayor peso (caída de la PR-AUC, media ± desviación estándar de 5 *folds*)

| Variable | Esta semana | Semana 6 |
|---|---|---|
| estancia (días) | 0.0132 ± 0.0014 | 0.0136 |
| servicio al ingreso | 0.0061 ± 0.0011 | 0.0061 |
| largo de la nota | 0.0054 ± 0.0002 | 0.0053 |
| servicio al alta | 0.0040 ± 0.0008 | 0.0044 |
| n.º de cultivos | 0.0038 ± 0.0008 | 0.0037 |
| destino al alta | 0.0037 ± 0.0009 | 0.0038 |

Fuente: elaboración propia a partir de [`reportes/importancia_resultados.json`](reportes/importancia_resultados.json) y [`reportes/datos_resultados.json`](reportes/datos_resultados.json).

Figura 5. Importancia de las variables de contexto

![Importancia de las variables de contexto](reportes/figuras/fig_imp_contexto.png)

Fuente: elaboración propia a partir de [`reportes/importancia_resultados.json`](reportes/importancia_resultados.json).

Como se aprecia en la Tabla 7 y en la Figura 5, dentro del contexto pesan sobre todo estancia (días), servicio al ingreso y largo de la nota, mientras que 10 de las 19 variables quedan por debajo de 0.0005. La suma de las caídas por variable (0.0401) es menor que la del bloque completo (0.1106); a criterio del autor, esto es coherente con que las variables de contexto compartan información entre sí, aunque no lo demuestra.

Figura 6. Términos de mayor coeficiente que pasaron el filtro de privacidad

![Términos de mayor coeficiente](reportes/figuras/fig_imp_terminos.png)

Fuente: elaboración propia a partir de [`reportes/importancia_terminos.csv`](reportes/importancia_terminos.csv).

Como se aprecia en la Figura 6, que muestra solo términos ya filtrados, entre *folds* la correlación de rangos de los coeficientes es 0.78 en las palabras y 0.77 en los bigramas. De los 20 términos de mayor coeficiente positivo se repiten en los 5 *folds* 15 palabras y 16 bigramas, frente a 3 y 2 del lado negativo. El filtro de privacidad excluyó 109 de 409 términos candidatos (45 por posible nombre propio, 36 por baja frecuencia y 33 por dígitos o símbolos), y se publican 60 términos ya filtrados.

A criterio del autor, los términos positivos (*induced*, *hematoma*, *revision*, *reaction*, *decubitus ulcer*, *wound infection*, y *fall* en el puesto 7 de las palabras) describen complicaciones de procedimientos, lesiones por presión, caídas y efectos adversos de medicamentos, las mismas familias de códigos de la etiqueta. Esta lectura es una interpretación y no un hallazgo. La importancia no es causalidad, los coeficientes de TF-IDF dependen de la escala y de la correlación entre términos, y, si los bloques comparten información, la permutación de cada uno por separado puede subestimar su peso.

#### Cómo reproducir la importancia de variables
- Requisitos: los mismos de la búsqueda de hiperparámetros (el `.env`, `data/processed/dataset.parquet` y las cachés de dominio y de variantes) y, además, la caché de conteos de `data/interim/cache_hp/`, que arma `python src/experimentos_hp.py --solo-conteos`. También lee `reportes/datos_folds.csv`, `reportes/datos_resultados.json`, `reportes/fe_resultados.json` y `reportes/hp_resultados.json`.
- Comando: `python src/importancia_variables.py`, con los parámetros de la sección `importancia` de `config/config.yaml`. La corrida del 28-10-2026 tomó 20.3 minutos en CPU, de modo que no fue necesario reducir las permutaciones. El modo `--prueba` corre 2 *folds* con 2 permutaciones, escribe en `data/interim/prueba_imp/` y deja su registro en [`logs/importancia_variables_prueba_20261028_123034.log`](logs/importancia_variables_prueba_20261028_123034.log), con el control de la caché y de la PR-AUC por *fold*. Una primera corrida de prueba falló al final por un choque de nombres de variable, que se corrigió antes de la corrida completa; su registro no se conservó.
- Las figuras se redibujan sin entrenar con `python src/figuras_imp.py`. Las cifras salen de [`logs/metrics_importancia.txt`](logs/metrics_importancia.txt), [`reportes/importancia_resultados.json`](reportes/importancia_resultados.json), [`reportes/importancia_grupos.csv`](reportes/importancia_grupos.csv) y [`reportes/importancia_terminos.csv`](reportes/importancia_terminos.csv).

### Variante D3: negativas que libera la equivalencia validada (rama `sprint3-etiqueta-d3`)

La equivalencia validada el 29-10-2026 (ver el punto 5 del EDA) marcó 41 códigos de la tabla de la etiqueta como no evento adverso. Ninguno de ellos pertenece al estrato A1 ni a sus equivalencias CIE-10-CM, por lo que ninguna positiva depende de ellos. Sin embargo, todos son del estrato A2, el cual excluye del sorteo de las negativas a toda hospitalización que tenga uno de sus códigos (`src/preprocesado.py`, líneas 66 a 69), y 32 de ellos tienen hospitalizaciones registradas en las tablas de la etiqueta.

En consecuencia, retirar esos códigos de la etiqueta no cambia ninguna positiva, pero libera 16 189 hospitalizaciones, todas de la época CIE-10 y con epicrisis, cuyos códigos A2 pertenecen todos a ese grupo. Frente a las 59 423 hospitalizaciones de esa época con epicrisis que hoy pueden sortearse como negativas, las liberadas serían el 21.4 % de las negativas de esa época en un nuevo sorteo.

El cambio se probó como una variante nueva, D3, sin modificar D2. HE2 y HE3 siguen con D2, que es la variante con la que se sorteó el lote de la revisión ciega.

#### Diseño, fijado antes de correr
Antes de correr se fijó la forma de calcular cada cantidad. Las cifras que en esta lista se presentan como de la corrida salen de ella y no formaban parte del diseño.

- Modelo: el vigente, A+B+C con la configuración que confirmó la búsqueda de hiperparámetros, sin cambios.
- D2: las mismas filas de entrenamiento de la semana 6 (en la corrida, 39 198 por *fold* en promedio).
- D3: las filas de D2 y el mismo número de ellas, pero en cada entrenamiento se reemplaza al azar, por liberadas, la proporción esperada de las negativas de la época CIE-10. En la corrida fueron entre 1 043 y 1 059 filas por *fold*, el 2.7 % del entrenamiento, y 1 313 de 48 998 en el entrenamiento final.
- Proporción esperada: la que tendrían las liberadas sin etiqueta dudosa entre las negativas de la época CIE-10 sin etiqueta dudosa, porque ni D2 ni D3 entrenan con las dudosas (códigos causales fuera de la tabla). En la corrida, el 20.1 % de las liberadas eran dudosas, frente al 8.6 % de las negativas de esa época en el corpus, y la proporción fue 19.2 %.
- Tasa de dudosas del corpus: se tomó de *train* y *test* juntos. Según un cálculo aparte con los datos locales de MIMIC-IV, que no queda en los archivos versionados, solo con *train* (8.3 %) la proporción habría sido 0.1919 y no 0.1924, con unas 3 filas menos por *fold*.
- Datos de las liberadas: la epicrisis se recupera y se filtra como en `src/preprocesado.py` (texto de más de 100 caracteres), y las variables de dominio y las marcas de etiqueta dudosa se calculan con las mismas funciones del corpus, en cachés aparte.
- Partición: los 5 *folds* de la semana 6 (`StratifiedGroupKFold` por paciente, semilla 42). La liberada de un paciente del corpus va a la misma partición y al mismo *fold* que ese paciente; la de un paciente nuevo va a *test* con probabilidad 0.20 (`test_size`) y, en *train*, a un *fold* al azar, siempre por paciente.
- Evaluaciones, las mismas para D2 y D3:
  1) común: las filas de validación (o de *test*) sin etiqueta dudosa, las mismas de la semana 6;
  2) ampliada: las de la común más liberadas del mismo *fold* (o del *test*), en la proporción esperada entre las negativas de la época CIE-10, con el mismo sorteo para las dos variantes (en la corrida, entre 315 y 334 por *fold* y 409 en *test*);
  3) liberadas marcadas: proporción de las liberadas del *fold* (o del *test*) con probabilidad de 0.5 o más, frente a la de las negativas de la época CIE-10 de la evaluación común, que en adelante se denominan negativas comunes.
- Regla: D3 se considera mejor que D2 si su PR-AUC en la evaluación ampliada supera a la de D2 en al menos 4 de los 5 *folds* y la diferencia media supera una desviación estándar de las diferencias por *fold*. Es la misma forma de la regla de la búsqueda de hiperparámetros.
- Prerregistro: la regla se escribió en el encabezado de `src/experimentos_d3.py` antes de la corrida corta de control (`--prueba`) y de la corrida completa, y no se modificó después. Sin embargo, el *script* no tiene un *commit* anterior a la corrida, y el registro de la corrida corta se borró antes de la corrida completa. Por ello, el repositorio no contiene una prueba con fecha de ese orden.
- Cambios posteriores: después de la corrida completa solo se corrigieron, en `src/experimentos_d3.py`, el comentario del modo `--prueba` y una importación sin uso, sin cambiar ningún cálculo.

#### Control de reproducción
D2 reprodujo la PR-AUC común de la semana 6 en los 5 *folds*, con el mismo número de filas de entrenamiento y sin diferencias hasta el sexto decimal. En *test* obtuvo 0.8671 (IC 95 %: 0.8589–0.8749), igual que en la semana 6.

#### Resultados
Tabla 8. PR-AUC por *fold* de D2 y D3 en las dos evaluaciones (validación cruzada de 5 *folds*)

| *Fold* | D2 común | D3 común | Diferencia común | D2 ampliada | D3 ampliada | Diferencia ampliada |
|---|---|---|---|---|---|---|
| 1 | 0.8567 | 0.8555 | -0.0012 | 0.8405 | 0.8434 | +0.0028 |
| 2 | 0.8527 | 0.8503 | -0.0025 | 0.8356 | 0.8364 | +0.0008 |
| 3 | 0.8467 | 0.8470 | +0.0003 | 0.8289 | 0.8334 | +0.0044 |
| 4 | 0.8542 | 0.8536 | -0.0006 | 0.8393 | 0.8417 | +0.0024 |
| 5 | 0.8566 | 0.8544 | -0.0022 | 0.8409 | 0.8415 | +0.0006 |
| Media | 0.8534 | 0.8522 | -0.0012 ± 0.0011 | 0.8370 | 0.8393 | +0.0022 ± 0.0016 |

Fuente: elaboración propia a partir de [`reportes/d3_folds.csv`](reportes/d3_folds.csv). Las diferencias se calculan con seis decimales. El *script* evaluó la regla con la media y la desviación redondeadas a cuatro decimales, y sin redondear (0.002207 y 0.001578) el resultado es el mismo.

Como se aprecia en la Tabla 8, D3 supera a D2 en la evaluación ampliada en los 5 *folds*, con una diferencia media de +0.0022 y una desviación estándar de 0.0016, de modo que se cumplen las dos condiciones de la regla. En la evaluación común, en cambio, D3 queda por debajo de D2 en 4 de los 5 *folds* (-0.0012 ± 0.0011). Ambas diferencias son pequeñas frente a la mejora de D2 sobre D0 en la semana 6 (+0.0103).

Tabla 9. Proporción de hospitalizaciones marcadas como evento (probabilidad de 0.5 o más)

| Variante | Liberadas, validación cruzada | Negativas comunes, validación cruzada | Liberadas, *test* | Negativas comunes, *test* |
|---|---|---|---|---|
| D2 | 0.4261 | 0.1873 | 0.4179 | 0.1725 |
| D3 | 0.3461 | 0.1775 | 0.3403 | 0.1655 |

Fuente: elaboración propia a partir de [`reportes/d3_resultados.json`](reportes/d3_resultados.json). En validación cruzada es la media de los 5 *folds*, sobre 10 399 liberadas de *train*; en *test*, sobre 2 539 liberadas.

Como se aprecia en la Tabla 9, D2 marca como evento a cuatro de cada diez liberadas (0.4261 en validación cruzada y 0.4179 en *test*), más del doble que a las negativas comunes (0.1873 y 0.1725). D3, que entrenó con liberadas como negativas, baja esa proporción a 0.3461 y 0.3403. Asimismo, la proporción de las negativas comunes baja en los 5 *folds*, de 0.1873 a 0.1775 en promedio, y en *test* de 0.1725 a 0.1655.

Tabla 10. Liberadas de *test* marcadas como evento, según los cinco códigos A2 más frecuentes entre las liberadas

| Código | Descripción | Liberadas en *test* | D2 | D3 |
|---|---|---|---|---|
| N17.0 | Insuficiencia renal aguda con necrosis tubular | 77 | 0.7532 | 0.6494 |
| B95 | Estreptococos y estafilococos como causa de enfermedades clasificadas en otros capítulos | 234 | 0.7051 | 0.6239 |
| J96.0 | Insuficiencia respiratoria aguda | 303 | 0.5446 | 0.4653 |
| N17.9 | Insuficiencia renal aguda no especificada | 1 517 | 0.4311 | 0.3276 |
| S22 | Fractura de costilla, esternón y columna torácica | 99 | 0.1919 | 0.1818 |

Fuente: elaboración propia a partir de [`reportes/d3_resultados.json`](reportes/d3_resultados.json), con las descripciones de [`data/catalogos/anexo02_equivalencia_cie10_oficial.csv`](data/catalogos/anexo02_equivalencia_cie10_oficial.csv), a las que se agregaron tildes y puntuación. Una hospitalización puede tener más de uno de estos códigos.

Como se aprecia en la Tabla 10, la proporción de marcadas cambia mucho según el código. Con D2 es mayor en la insuficiencia renal aguda con necrosis tubular (0.7532) y en los estreptococos y estafilococos como causa de enfermedad (0.7051), mientras que en las fracturas de costilla, esternón y columna torácica (0.1919) queda cerca de la de las negativas comunes.

Figura 7. PR-AUC por *fold* y hospitalizaciones de *test* marcadas como evento

![PR-AUC por fold y marcadas como evento](reportes/figuras/fig_d3_resultados.png)

Fuente: elaboración propia a partir de [`reportes/d3_folds.csv`](reportes/d3_folds.csv) y [`reportes/d3_resultados.json`](reportes/d3_resultados.json).

En el gráfico izquierdo de la Figura 7, el eje x es el *fold* y el eje y la PR-AUC, con líneas continuas para la evaluación común y discontinuas para la ampliada. En el derecho, cada barra es la proporción de hospitalizaciones de *test* con probabilidad de 0.5 o más, y la mayor diferencia entre D2 y D3 se observa en las liberadas.

#### *Test* (una sola medición)
Tabla 11. Medición única en *test* de D2 y D3

| Variante | PR-AUC común | IC 95 % | PR-AUC ampliada | ROC-AUC común | Sensibilidad | Especificidad común | Especificidad ampliada |
|---|---|---|---|---|---|---|---|
| D2 | 0.8671 | 0.8589–0.8749 | 0.8518 | 0.8706 | 0.7689 | 0.8038 | 0.7892 |
| D3 | 0.8652 | 0.8571–0.8735 | 0.8533 | 0.8695 | 0.7634 | 0.8030 | 0.7935 |

Fuente: elaboración propia a partir de [`reportes/d3_resultados.json`](reportes/d3_resultados.json). La sensibilidad es la misma en las dos evaluaciones, porque la ampliada solo agrega negativas.

Como se aprecia en la Tabla 11, el *test* repite el orden de la validación cruzada, ya que D3 queda por encima en la evaluación ampliada (0.8533 frente a 0.8518) y por debajo en la común (0.8652 frente a 0.8671). Los intervalos de confianza de la evaluación común, remuestreando pacientes 200 veces, se solapan.

#### Qué significan estos resultados
Es preciso tomar en consideración que la evaluación ampliada cuenta a las liberadas como negativas, que es justamente el supuesto con el que se entrena D3. Por ello, la mejora de D3 en esa evaluación muestra que aprendió a tratar a las liberadas como negativas, pero no demuestra que lo sean.

Por otra parte, que D2 marque como evento a más del doble de liberadas que de negativas comunes indica que, para el modelo, las liberadas se parecen más a las positivas que las demás negativas. Hay al menos dos explicaciones, y el experimento no permite distinguir entre ellas. La primera es que en parte de ellas haya un evento de la atención que la etiqueta no registra con un código de causa explícita, y la segunda, que el modelo responda a la gravedad del cuadro clínico y no a un evento.

Tabla 12. Perfil de las liberadas frente a las negativas y las positivas de la época CIE-10 del corpus (número de hospitalizaciones, medianas y proporción con paso por UCI)

| Grupo | Hospitalizaciones | Largo de la epicrisis (caracteres) | Estancia (días) | Edad (años) | Medicamentos distintos | Proporción con paso por UCI |
|---|---|---|---|---|---|---|
| Negativas de la época CIE-10 | 8 540 | 9 524 | 2.84 | 61 | 18 | 0.1341 |
| Liberadas | 12 938 | 11 692 | 4.44 | 67 | 24 | 0.2468 |
| Positivas de la época CIE-10 | 9 051 | 12 393 | 6.47 | 66 | 31 | 0.3201 |

Fuente: elaboración propia a partir de [`reportes/d3_perfil_liberadas.json`](reportes/d3_perfil_liberadas.json). Los tres grupos van sin etiqueta dudosa, con *train* y *test* juntos, como en el EDA.

Como se aprecia en la Tabla 12, las liberadas quedan entre las negativas y las positivas de la época CIE-10 en el largo de la epicrisis, la estancia, los medicamentos y el paso por UCI, y tienen la mayor edad mediana (67 años). La estancia y el largo de la nota son dos de las tres variables de contexto de mayor peso del modelo (Tabla 7), por lo que este perfil es coherente con la segunda explicación. Sin embargo, en el corpus la etiqueta también se asocia con la estancia y con el largo de la nota (correlaciones de Spearman de 0.306 y 0.182 en el punto 6 del EDA), de modo que el perfil tampoco permite elegir entre ellas.

En consecuencia, para saber cuántas liberadas son negativas verdaderas sería necesario leer la epicrisis de una muestra de ellas, como en la revisión ciega. Mientras esa revisión no se haga, la diferencia entre D2 y D3 depende de un supuesto sobre la etiqueta que este experimento no puede comprobar.

#### Decisión y siguiente paso
- Por la regla fijada antes de la corrida, D3 se considera mejor que D2 en la evaluación ampliada (+0.0022 ± 0.0016, 5 de 5 *folds*). Esa evaluación supone que las liberadas son negativas verdaderas, y en la evaluación común D3 queda por debajo de D2 (-0.0012 ± 0.0011, 4 de 5 *folds*).
- HE2 y HE3 siguen con D2, que es la variante con la que se sorteó el lote de la revisión ciega.
- La regla no establecía si D3 debía reemplazar a D2 como referencia. El 29-10-2026 se decidió mantener D2 como referencia de los siguientes experimentos del Sprint 3, y D3 queda documentada como variante.

#### Cómo reproducir la variante D3
- Requisitos: los de la búsqueda de hiperparámetros (el `.env`, `data/processed/dataset.parquet` y las cachés de dominio y de variantes). Además, las tablas de la etiqueta que deja la ingesta en `data/interim/` (`a1_tier_a.csv`, `equivalencias_cm.csv`, `positivos_cie9.csv` y `epoca.parquet`), la lista de hospitalizaciones con epicrisis que arma `src/eda_variables.py` (`data/interim/hadm_con_epicrisis.parquet`) y la equivalencia validada de `data/catalogos/`.
- Comandos de la corrida del 29-10-2026, en este orden:
  1) `python src/negativas_liberadas.py` identifica las liberadas, recupera su epicrisis y calcula sus variables con cachés propias en `data/interim/`, fuera de git (menos de 2 minutos);
  2) `python src/experimentos_d3.py` compara D2 y D3 en los 5 *folds* y en *test* (82.6 minutos en CPU);
  3) `python src/perfil_liberadas.py` describe a las liberadas sin entrenar ningún modelo (unos segundos).
- El primer paso se ejecutó dos veces el 29-10-2026 ([`logs/negativas_liberadas_20261029_110350.log`](logs/negativas_liberadas_20261029_110350.log) y [`logs/negativas_liberadas_20261029_124215.log`](logs/negativas_liberadas_20261029_124215.log)). La segunda ejecución, posterior a la corrida de D3 y hecha con la equivalencia publicada en el repositorio, solo agregó al resumen la regla del EDA de escribir como <10 los conteos por código menores de 10. Produjo las mismas 16 189 liberadas, con contenido idéntico.
- Modo de control: `python src/experimentos_d3.py --prueba` corre el flujo completo con 4 000 filas de *train* y 1 500 de *test*, pero escribe en las mismas salidas, por lo que después se debe repetir la corrida completa.
- Las cifras de esta sección salen de [`logs/metrics_d3.txt`](logs/metrics_d3.txt), [`reportes/d3_resultados.json`](reportes/d3_resultados.json), [`reportes/d3_folds.csv`](reportes/d3_folds.csv), [`reportes/negativas_liberadas_resumen.json`](reportes/negativas_liberadas_resumen.json) y [`reportes/d3_perfil_liberadas.json`](reportes/d3_perfil_liberadas.json). Los registros de las corridas son [`logs/experimentos_d3_20261029_111253.log`](logs/experimentos_d3_20261029_111253.log) y [`logs/perfil_liberadas_20261029_132145.log`](logs/perfil_liberadas_20261029_132145.log).

### Uso del modelo: validación por personal calificado

Es preciso tomar en consideración que la PR-AUC mide la concordancia del modelo con la etiqueta construida a partir de los códigos de diagnóstico, y no con la presencia de eventos adversos reales. Con la prevalencia real, de cada 100 alertas del modelo vigente unas 60 tendrían evento según los códigos y unas 40 serían falsas alarmas, y el modelo detectaría 2 121 de cada 2 759 eventos codificados (Tabla 5). Por ello, el modelo cumple una función de tamizaje que orienta la revisión, pero no reemplaza la lectura de la epicrisis.

A criterio del autor, el juicio clínico no se delega a la inteligencia artificial, dado que decidir si un evento ocurrió durante la atención exige interpretar al paciente singular en su contexto. Este criterio concuerda con la Directiva N.º 7-OGCyH-ESSALUD-2020 (Seguro Social de Salud [EsSalud], 2020), la cual asigna a la Oficina de Calidad de la IPRESS, o a quien haga sus veces, la validación de cada registro (artículos 17 y 19.1). Es decir, ese personal determina si el registro corresponde o no a un evento relacionado con la seguridad del paciente.

De igual forma, Griffin y Resar (2009) recomiendan que el equipo de revisión con la herramienta de disparadores del IHI (*Global Trigger Tool*) esté formado por al menos tres personas. Se trata de dos revisores con formación clínica, entre los cuales los profesionales de enfermería con experiencia han sido los mejores revisores, y de un médico que valida los eventos adversos encontrados y su severidad (p. 7).

Por consiguiente, se recomienda que toda epicrisis que el modelo marque como evento sea validada por personal calificado antes de notificarse como evento adverso o de pasar a la priorización GEMSES, tal como se hace en la revisión ciega de HE2 y HE3.

Referencias:

- Griffin, F. A. y Resar, R. K. (2009). *IHI Global Trigger Tool for measuring adverse events* (2.ª ed.). IHI Innovation Series white paper. Institute for Healthcare Improvement. https://www.ihi.org/resources/white-papers/ihi-global-trigger-tool-measuring-adverse-events
- Seguro Social de Salud [EsSalud]. (2020). *Directiva de Gerencia General N.º 7-OGCyH-ESSALUD-2020 V.01: Registro, notificación y gestión de los eventos relacionados con la seguridad del paciente en ESSALUD*. Aprobada por la Resolución de Gerencia General N.º 402-GG-ESSALUD-2020, del 4 de marzo de 2020. Primera edición impresa: Lima, marzo de 2021.

---

## 🎛️ Semana 8 · Sprint 3: búsqueda con *pruning*, registro de ensayos y artefactos

El trabajo de esta semana está en la rama `sprint3-hiperparametros-pruning`. Las tablas y las figuras de esta sección también están en el cuaderno [`notebooks/07_sprint3_semana8_hiperparametros_pruning.ipynb`](notebooks/07_sprint3_semana8_hiperparametros_pruning.ipynb), el cual lee los resultados sin volver a entrenar.

La semana 8 completa la búsqueda de la semana 7 con lo que pide la lámina 21 del material de esa semana (Rodríguez, 2026). Se trata de experimentos comparables entre la búsqueda aleatoria y la bayesiana con *pruning*, de registros y artefactos guardados, de una tabla *top-k* con un gráfico de evolución y del resumen del espacio, el presupuesto y la decisión. El *pruning*, también denominado poda de ensayos, consiste en detener un ensayo antes de terminarlo cuando sus resultados intermedios ya indican que no competirá con los mejores.

### Diseño, fijado antes de correr
El diseño se escribió en [`config/config.yaml`](config/config.yaml) (sección `hiperparametros_pruning`) y quedó en un *commit* anterior a la corrida. Antes de ese *commit*, el flujo se revisó con una corrida corta en una muestra de 4 000 epicrisis de *train* ([`logs/experimentos_hp_pruning_prueba_20261102_130424.log`](logs/experimentos_hp_pruning_prueba_20261102_130424.log)).

- Modelo, datos y espacio: los de la semana 7 sin cambios, es decir, D2 con A+B+C, los siete hiperparámetros de la Tabla 1 y la PR-AUC media de 3 *folds* por paciente con semilla 42, en las epicrisis de validación sin etiqueta dudosa.
- *Pruning* por *fold*: la regresión logística no tiene el *early stopping* nativo que la lámina 13 asocia a XGBoost, LightGBM y redes neuronales. Por ello, cada ensayo se evalúa *fold* por *fold* e informa a Optuna (Akiba et al., 2019) la PR-AUC media de los *folds* ya evaluados. El `MedianPruner` lo corta si su mejor valor intermedio queda por debajo de la mediana de los ensayos completos de la misma búsqueda en ese *fold*, una vez que hay 5 ensayos completos.
- Presupuesto: 30 ensayos por método, el mínimo de la lámina 13, con 10 al azar antes del TPE, dentro de los 10 a 20 que sugiere la lámina 7. Cada ensayo tiene un límite de 600 s, revisado después de cada *fold*, y cada búsqueda uno de 240 minutos.
- Mismos ensayos: con la misma semilla, los 15 primeros ensayos de la aleatoria repiten los de la semana 7, lo cual permite medir el efecto del *pruning* sobre las mismas configuraciones. Asimismo, los 10 primeros de la bayesiana coinciden con los 10 primeros de la aleatoria y se evaluaron una sola vez.
- Iteraciones: como pide la lámina 15, se registra el número de iteraciones de la regresión (liblinear) en cada *fold*. Además, se registra si el ajuste convergió.
- Regla y *test*: la regla es la de la semana 7. La candidata, es decir, la configuración completa de mayor PR-AUC media en las dos búsquedas, se confirma frente a la actual con los 5 *folds* del proyecto. A diferencia de la semana 7, el *test* se mide solo si la regla la adopta, después de aplicarla.
- Respaldo: la lámina 20 pide elegir, junto con la ganadora, 1 o 2 configuraciones de respaldo. Se eligen las 2 de mayor PR-AUC media en 3 *folds*, distintas de la ganadora, entre los ensayos completos de las semanas 7 y 8, y se confirman con los 5 *folds*.

### Control de reproducción
La configuración actual, medida *fold* por *fold* en los 3 *folds* de la búsqueda, obtuvo una PR-AUC media de 0.8498 ± 0.0009, con una diferencia máxima por *fold* de 0 frente a la semana 7. Asimismo, los 15 primeros ensayos de la aleatoria repitieron las configuraciones de la semana 7, y sus *folds* evaluados reproducen los de esa semana, con una diferencia máxima de 0. En consecuencia, las diferencias que siguen se deben al *pruning* y al presupuesto, y no a un cambio en los datos o en el cálculo.

### Corrida interrumpida y retomada
La corrida comenzó el 2 de noviembre y su *log*, `logs/experimentos_hp_pruning_20261102_131402.log`, termina a las 21:59:48, después de 8.8 horas, con el control de la curva de aprendizaje. Hasta ese momento había hecho las dos búsquedas, la confirmación, el *test*, el respaldo y la curva, de modo que se detuvo al comenzar el último paso, el de los modelos. El registro de eventos de Windows del equipo anota un reinicio a las 22:01 (eventos 109, 6006 y 6005) y ningún apagado inesperado. A criterio del autor, ese reinicio detuvo la corrida, dado que el *log* termina poco antes. En ese *log*, un paso de la curva (*fold* 3, fracción 0.5) figura con 19 335 s, dado que coincidió con una suspensión del equipo entre las 16:06 y las 21:26, que consta en el mismo registro de eventos.

La corrida se retomó el 4 de noviembre de 2026 con el mismo diseño y con el *script* corregido en la lectura de C, como se explica más adelante. Además, parte de su código se reorganizó en funciones, y el *script* se probó con `--prueba` antes de retomar la corrida (`logs/experimentos_hp_pruning_prueba_20261104_133609.log`). El *script* tomó de la caché los *folds* ya calculados de la búsqueda, con su tiempo original, y las confirmaciones con 5 *folds*. Luego calculó de nuevo el *test* y la curva, y por primera vez los modelos, como consta en `logs/experimentos_hp_pruning_20261104_133819.log`. Como se comprueba en la sección 3 del cuaderno, los 60 ensayos, la regla, el *test*, el respaldo y la curva coinciden con los del 2 de noviembre.

Asimismo, en el *log* del 2 de noviembre el control de las mismas configuraciones dio falso, y la importancia contó 46 configuraciones distintas en lugar de 43. La causa fue la lectura de C en `reportes/hp_ensayos.csv`, cuyo último dígito cambiaba con el lector por defecto de pandas, de modo que algunas configuraciones de la semana 7 no se reconocían como iguales a las mismas de la semana 8. Se corrigió con una lectura exacta antes de retomar la corrida, y la corrección cambió ese control y la importancia de los hiperparámetros, pero no los ensayos, la decisión, el *test* ni el respaldo.

### Resultados de la búsqueda
Figura 8. Mejor resultado acumulado de cada búsqueda y resultado de cada ensayo de la semana 8

![Mejor resultado acumulado y resultado de cada ensayo de la semana 8](reportes/figuras/fig_hp_pruning_evolucion.png)

Fuente: elaboración propia a partir de [`reportes/hp_pruning_ensayos.csv`](reportes/hp_pruning_ensayos.csv) y [`reportes/hp_ensayos.csv`](reportes/hp_ensayos.csv). Las diferencias se calculan con los valores sin redondear.

Como se aprecia en la Figura 8, la mejor configuración completa de la semana 8 salió de la búsqueda bayesiana, en el ensayo 25, con una PR-AUC media de 0.8515, es decir, 0.0018 por encima de la configuración actual en los mismos 3 *folds*. El mejor resultado de la semana 7 había sido 0.8480. Asimismo, 4 ensayos completos superan a la actual en los 3 *folds* y, como se fijó antes de correr, la mejor configuración debe confirmarse con los 5 *folds* (Tabla 15).

Tabla 13. Las 10 configuraciones con mayor PR-AUC media en 3 *folds* (ensayos completos de las semanas 7 y 8 y la configuración actual)

| Puesto | Ensayo | Hiperparámetros | PR-AUC (media ± desv.) | Tiempo (s) | Notas |
|---|---|---|---|---|---|
| 1 | semana 8 · bayesiana #25 | C 1.87 · A 60 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí | 0.8515 ± 0.0006 | 291 | ganadora |
| 2 | semana 8 · aleatoria #24 | C 1.44 · A 60 000/3 · B 20 000/5 · balanced · sublinear_tf no | 0.8514 ± 0.0021 | 233 | respaldo 1 |
| 3 | semana 8 · bayesiana #26 | C 1.51 · A 10 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí | 0.8513 ± 0.0009 | 224 | respaldo 2 |
| 4 | semana 8 · aleatoria #25 | C 1.23 · A 40 000/2 · B 20 000/5 · balanced · sublinear_tf sí | 0.8500 ± 0.0008 | 216 | |
| 5 | configuración actual (referencia) | C 1 · A 20 000/3 · B 20 000/3 · balanced · sublinear_tf sí | 0.8498 ± 0.0009 | 176 | |
| 6 | semana 8 · bayesiana #27 | C 0.652 · A 60 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí | 0.8489 ± 0.0011 | 166 | |
| 7 | semana 8 · bayesiana #29 | C 3.38 · A 60 000/2 · B 40 000/5 · sin pesos · sublinear_tf sí | 0.8489 ± 0.0004 | 328 | |
| 8 | semana 7 · bayesiana #14 | C 2.32 · A 10 000/3 · B 10 000/2 · sin pesos · sublinear_tf no | 0.8480 ± 0.0024 | 202 | |
| 9 | semana 8 · bayesiana #24 | C 3.22 · A 10 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí | 0.8476 ± 0.0006 | 302 | |
| 10 | semana 7 · bayesiana #10 | C 1.23 · A 60 000/3 · B 10 000/2 · balanced · sublinear_tf sí | 0.8472 ± 0.0011 | 166 | |

Fuente: elaboración propia a partir de [`reportes/hp_pruning_topk.csv`](reportes/hp_pruning_topk.csv).

Como se aprecia en la Tabla 13, el primer puesto corresponde al ensayo 25 de la búsqueda bayesiana de la semana 8, con 0.8515. La tabla lleva el tiempo de cada configuración y, en las notas, su papel en la decisión (ganadora o respaldo).

### Efecto del *pruning* en el costo
Figura 9. Costo acumulado de cada búsqueda y estado de los ensayos de la semana 8

![Costo acumulado y estado de los ensayos](reportes/figuras/fig_hp_pruning_costo.png)

Fuente: elaboración propia a partir de [`reportes/hp_pruning_ensayos.csv`](reportes/hp_pruning_ensayos.csv) y [`reportes/hp_ensayos.csv`](reportes/hp_ensayos.csv).

Tabla 14. Ensayos, *folds* y minutos de las búsquedas sin *pruning* (semana 7) y con *pruning* (semana 8)

| Indicador | Semana 7 | Semana 8 |
|---|---|---|
| Ensayos por método (aleatoria / bayesiana) | 15 / 15 | 30 / 30 |
| Ensayos cortados por el *pruning* o por tiempo (aleatoria / bayesiana) | 0 / 0 | 15 / 12 |
| Configuraciones distintas evaluadas | 25 | 50 |
| *Folds* evaluados en esas configuraciones | 75 | 102 de 150 |
| Minutos de cómputo de la búsqueda | 70.6 | 121.3 |
| Mismos 15 ensayos de la aleatoria: *folds* evaluados | 45 | 31 |
| Mismos 15 ensayos de la aleatoria: minutos | 32.8 | 25.1 |
| Mejor PR-AUC media de un ensayo completo (3 *folds*) | 0.8480 | 0.8515 |

Fuente: elaboración propia a partir de [`reportes/hp_pruning_resultados.json`](reportes/hp_pruning_resultados.json) y [`reportes/hp_ensayos.csv`](reportes/hp_ensayos.csv). Los 70.6 minutos de la semana 7 suman solo sus 25 configuraciones distintas, mientras que los 73.2 que informa para la búsqueda la sección de la semana 7 del README incluyen además la evaluación de la configuración actual en los 3 *folds* (2.6 minutos).

Como se aprecia en la Figura 9 y en la Tabla 14, se cortaron 15 de 30 ensayos de la aleatoria y 12 de 30 de la bayesiana, todos por el *pruning*. En las dos búsquedas se evaluaron 102 de los 150 *folds* que habrían requerido sin *pruning* las 50 configuraciones distintas. Con ello se estima un ahorro de unos 56 minutos, para lo cual cada *fold* no evaluado se valoró con el tiempo medio de los *folds* evaluados del mismo ensayo. Sobre los mismos 15 ensayos de la aleatoria, el *pruning* evaluó 31 de 45 *folds* y no cortó ninguno de los cinco que fueron los mejores en la semana 7. El máximo de iteraciones de la regresión fue de 53, frente al tope de 2 000, y todos los ajustes de la búsqueda convergieron.

### Importancia de los hiperparámetros
Se usó el evaluador por defecto de Optuna 5.0.0, es decir, PED-ANOVA (Watanabe et al., 2023), el cual compara la distribución de cada hiperparámetro en los mejores ensayos con su distribución en todos los ensayos. Se aplicó a las 43 configuraciones completas y distintas de las cuatro búsquedas, con un cuantil objetivo de 0.116, ajustado para dejar 5 configuraciones sobre él, dado que la documentación de Optuna recomienda al menos 5.

Figura 10. Importancia de los hiperparámetros

![Importancia de los hiperparámetros](reportes/figuras/fig_hp_pruning_importancia.png)

Fuente: elaboración propia a partir de [`reportes/hp_pruning_resultados.json`](reportes/hp_pruning_resultados.json).

Como se aprecia en la Figura 10, C obtiene la mayor importancia (0.83), seguido del máximo de bigramas (0.09). Este resultado concuerda con la Figura 2 de la semana 7, donde las medianas de la PR-AUC cambiaban sobre todo con C. A criterio del autor, el resultado se toma como orden de magnitud, porque la medida es relativa a los rangos probados.

### Confirmación con los 5 *folds*, decisión y respaldo
La candidata es la configuración completa con mayor PR-AUC media de las dos búsquedas, es decir, la del ensayo 25 de la bayesiana (C 1.87 · A 60 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí). Con los 5 *folds* del proyecto se confirmó frente a la actual y se midieron también las dos configuraciones de respaldo. Al respecto, el respaldo 1 es el ensayo 24 de la búsqueda aleatoria de la semana 8 (C 1.44 · A 60 000/3 · B 20 000/5 · balanced · sublinear_tf no). Asimismo, el respaldo 2 es el ensayo 26 de la búsqueda bayesiana de la semana 8 (C 1.51 · A 10 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí).

Tabla 15. PR-AUC por *fold* de la configuración actual, la candidata y las de respaldo (validación cruzada de 5 *folds*)

| *Fold* | Actual | Candidata | Respaldo 1 | Respaldo 2 |
|---|---|---|---|---|
| 1 | 0.8567 | 0.8587 | 0.8595 | 0.8585 |
| 2 | 0.8527 | 0.8539 | 0.8551 | 0.8535 |
| 3 | 0.8467 | 0.8487 | 0.8472 | 0.8484 |
| 4 | 0.8542 | 0.8548 | 0.8558 | 0.8547 |
| 5 | 0.8566 | 0.8575 | 0.8591 | 0.8576 |
| Media | 0.8534 | 0.8547 | 0.8553 | 0.8545 |

Fuente: elaboración propia a partir de [`reportes/hp_pruning_resultados.json`](reportes/hp_pruning_resultados.json). Las diferencias se calculan con los valores sin redondear.

Como se aprecia en la Tabla 15, la candidata superó a la actual en 5 de 5 *folds*, con una diferencia media de +0.0014 y una desviación estándar de las diferencias de 0.0006. Por consiguiente, se cumplen las dos condiciones de la regla y la candidata reemplaza a la actual. El respaldo 1 supera a la ganadora en la PR-AUC media de 5 *folds* (0.8553 frente a 0.8547) y en 4 de 5 *folds*. Sin embargo, la regla prerregistrada se aplica solo a la candidata, por lo que esa diferencia se informa y no cambia la decisión. Además, aun si se le aplicara la regla, su diferencia media con la ganadora (+0.0006) no supera la desviación estándar de esas diferencias (0.0013), por lo que no cumpliría la segunda condición. En cuanto al tamaño, en el primer *fold* de la búsqueda la ganadora usa 87 534 atributos, frente a 67 534 del respaldo 1 y 50 091 del respaldo 2.

Tabla 16. Medición en *test* de la configuración actual y de la candidata

| Configuración | PR-AUC sin etiqueta dudosa | IC 95 % | PR-AUC con todas las epicrisis | ROC-AUC | Sensibilidad | Especificidad | Brier |
|---|---|---|---|---|---|---|---|
| Actual | 0.8671 | 0.8589–0.8749 | 0.8580 | 0.8706 | 0.7689 | 0.8038 | 0.1462 |
| Candidata | 0.8670 | 0.8593–0.8745 | 0.8581 | 0.8699 | 0.7629 | 0.8110 | 0.1464 |

Fuente: elaboración propia a partir de [`reportes/hp_pruning_resultados.json`](reportes/hp_pruning_resultados.json). La ROC-AUC, la sensibilidad, la especificidad y el Brier se miden en las epicrisis sin etiqueta dudosa. La sensibilidad y la especificidad usan el umbral de 0.5, el intervalo de confianza remuestrea pacientes 200 veces y el Brier es el error cuadrático medio de la probabilidad. El *test* se calculó en la corrida del 2 de noviembre y de nuevo en la retomada, con los mismos valores.

Como se aprecia en la Tabla 16, en *test* la candidata obtuvo una PR-AUC de 0.8670 sin etiqueta dudosa, frente a 0.8671 de la actual, es decir, una diferencia de -0.0001, con intervalos de confianza que se solapan. La configuración actual repite los valores de *test* de la semana 7. A criterio del autor, la mejora de la candidata es consistente entre *folds*, pero su magnitud (+0.0014 en validación cruzada) no se aprecia en *test*, por lo que el cambio de configuración no tiene efecto práctico.

### Curva de aprendizaje y control del sobreajuste
La lámina 16 pide guardar la curva de entrenamiento, y el sílabo pone en la semana 8 el control del sobreajuste (*overfitting*). A criterio del autor, en una regresión logística esa curva corresponde a la curva de aprendizaje, es decir, a la PR-AUC según el número de filas de entrenamiento. Para ello, la configuración ganadora se entrenó con las fracciones 0.1, 0.25, 0.5 y 1 de las filas de entrenamiento de cada uno de los 5 *folds* del proyecto. Luego, la PR-AUC se midió en esas mismas filas y en las epicrisis de validación sin etiqueta dudosa.

Figura 11. Curva de aprendizaje de la configuración ganadora

![Curva de aprendizaje de la configuración ganadora](reportes/figuras/fig_hp_pruning_curva.png)

Fuente: elaboración propia a partir de [`reportes/hp_pruning_curva.csv`](reportes/hp_pruning_curva.csv). La brecha y las diferencias se calculan con los valores sin redondear.

Como se aprecia en la Figura 11, con todas las filas la PR-AUC fue 0.9687 en entrenamiento y 0.8547 en validación, una brecha de 0.1140, mientras que con 3 920 filas la brecha fue de 0.1815. Entre 19 599 y 39 198 filas, la PR-AUC de validación cambió +0.0105 en promedio y subió en 5 de 5 *folds*. De esta manera, la curva todavía no se aplana. A criterio del autor, mientras eso ocurra, ampliar el número de epicrisis de entrenamiento tiene más recorrido que seguir ajustando hiperparámetros en este espacio.

### Registro de ensayos y artefactos
El registro [`logs/hpo_runs.csv`](logs/hpo_runs.csv) reúne los 90 ensayos de las semanas 7 y 8 con las columnas de la lámina 16 (`trial_id`, `params`, `seed`, `split_cfg`, `metric_mean`, `metric_std` y `tiempo_s`), además del método, si usó *pruning*, los *folds* evaluados, el estado y el máximo de iteraciones. El detalle por *fold* de la semana 8 está en [`reportes/hp_pruning_ensayos.csv`](reportes/hp_pruning_ensayos.csv), y el resumen de la corrida en [`logs/metrics_hp_pruning.txt`](logs/metrics_hp_pruning.txt).

La ganadora y las de respaldo se reentrenaron con el *pipeline* de `src/features.py` en todas las filas de entrenamiento de D2 y se guardaron con `joblib` en `models/`. Como se aprecia en la Tabla 17, cada archivo lleva su huella SHA-256 y, en 2 000 filas de *train*, dio las mismas probabilidades que el modelo evaluado con la caché de conteos.

Tabla 17. Modelos guardados (fuera de git)

| Rol | Archivo | Hiperparámetros | MiB | SHA-256 (inicio) | Diferencia máxima con la caché |
|---|---|---|---|---|---|
| ganadora | `hp_pruning_ganadora.joblib` | C 1.87 · A 60 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí | 2.0 | `50e5c114f372b503…` | 1.8e-15 |
| respaldo 1 | `hp_pruning_respaldo_1.joblib` | C 1.44 · A 60 000/3 · B 20 000/5 · balanced · sublinear_tf no | 1.5 | `33dd9f129c328a34…` | 1.4e-15 |
| respaldo 2 | `hp_pruning_respaldo_2.joblib` | C 1.51 · A 10 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí | 1.1 | `6b6a0ab09bcf5e94…` | 2.3e-15 |

Fuente: elaboración propia a partir de [`reportes/hp_pruning_resultados.json`](reportes/hp_pruning_resultados.json), donde están las huellas completas.

Los modelos no se suben al repositorio, porque su vocabulario sale de las notas de MIMIC-IV y la licencia de PhysioNet no permite publicarlas. Tampoco se guardó el mejor modelo de cada ensayo, como sugiere la lámina 16, dado que serían decenas de modelos con ese mismo vocabulario. A criterio del autor, el registro de cada ensayo con su configuración, su semilla y su partición permite reconstruir cualquiera de ellos con el mismo *script*. Asimismo, a criterio del autor, el registro, la tabla *top-k* y las figuras cumplen en forma estática el papel del tablero de experimentos que el sílabo pone en la semana 8, sin las herramientas MLflow o W&B que menciona la lámina 16.

### Tiempo de cómputo
Las dos búsquedas sumaron 121.3 minutos de cálculo, es decir, la suma de los tiempos de sus ensayos (70.5 la aleatoria y 50.8 la bayesiana, sin los 10 ensayos que esta tomó de la aleatoria), frente a 70.6 minutos de la semana 7. Según el *log* del 2 de noviembre, la búsqueda aleatoria tomó 70.5 minutos de reloj y la bayesiana 50.9. En [`reportes/hp_pruning_resultados.json`](reportes/hp_pruning_resultados.json), en cambio, esos tiempos figuran con 0.1 s y 0.2 s, porque corresponden a la corrida retomada, que tomó las búsquedas de la caché. La corrida del 2 de noviembre se detuvo después de 8.8 horas, de las cuales 5.4 corresponden al paso de la curva que coincidió con la suspensión del equipo. La corrida retomada el 4 de noviembre de 2026 tomó 64.3 minutos, de los cuales 35.2 fueron de la curva de aprendizaje y 23.7 de los modelos. El resto, 5.4 minutos, corresponde a la carga de los datos y de las cachés y al *test*, que según las horas del *log* ocupó casi todo ese tiempo.

### Decisión y siguiente paso
- Se adopta la candidata, es decir, D2 con A+B+C, C 1.87 · A 60 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí. La regla prerregistrada la adoptó con los 5 *folds*, aunque en *test* su PR-AUC fue de 0.8670 frente a 0.8671 de la actual.
- *Pruning*: con el mismo diseño se evaluaron 102 de 150 *folds*, y no se cortó ninguno de los cinco mejores ensayos de la búsqueda aleatoria de la semana 7, los cuales se repitieron en la semana 8.
- Respaldo: el respaldo 1 es el ensayo 24 de la búsqueda aleatoria de la semana 8 y el respaldo 2 es el ensayo 26 de la búsqueda bayesiana de la semana 8, con los modelos guardados fuera de git.
- Curva de aprendizaje: la curva todavía sube en el último tramo, por lo que, a criterio del autor, ampliar las epicrisis de entrenamiento tiene más recorrido que nuevas búsquedas en este espacio.
- Revisión ciega: el lote no se regenera y HE2 y HE3 se refieren a la configuración con la que se muestreó.
- HE1: se decidió evaluarla con la configuración actual, que es la del lote de la revisión ciega y la del modelo adoptado de la matriz de consistencia v4, y repetirla con la candidata como análisis de sensibilidad. La adopción de la candidata por la regla no cambia ese modelo, y el prerregistro está en la sección `he1_estratos` de `config/config.yaml`.
- Siguiente experimento del Sprint 3: evaluar el modelo por servicio, grupo de edad y decil de largo frente al modelo de contexto, y recalibrar las probabilidades a la prevalencia real.

### Cómo reproducir la semana 8
- Requisitos: los mismos de la semana 7 y la caché de conteos de `data/interim/cache_hp/`, que arma `python src/experimentos_hp.py --solo-conteos`.
- Comando único: `python src/experimentos_hp_pruning.py`. Hace las dos búsquedas, la confirmación, el respaldo, la importancia, la curva de aprendizaje y los modelos, y escribe sus salidas en `reportes/`, `logs/` y `models/`.
- Prueba y figuras: `python src/experimentos_hp_pruning.py --prueba` corre una versión corta en una muestra, escribe sus resultados en `data/interim/prueba_hp_pruning/` y deja su *log* en `logs/`. Las figuras se redibujan sin entrenar con `python src/figuras_hp_pruning.py`.
- Caché: cada *fold* de la búsqueda queda en `data/interim/cache_hp/resultados_semana8.json` y cada confirmación con 5 *folds* en `data/interim/cache_hp/resultados.json`. Si la corrida se interrumpe, al repetir el comando se toman de ahí, con su tiempo original, y se calculan de nuevo el *test*, la curva y los modelos, como ocurrió con la corrida del 2 de noviembre. Para repetir la búsqueda desde cero se borra el primero.

Referencias: Akiba, T., Sano, S., Yanase, T., Ohta, T. y Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD 2019*. Watanabe, S., Bansal, A. y Hutter, F. (2023). PED-ANOVA: Efficiently quantifying hyperparameter importance in arbitrary subspaces. *IJCAI 2023*. Rodríguez, G. (2026). *Búsqueda de hiperparámetros* [Diapositivas, material de la semana 7]. MIA-14, Universidad Nacional de Ingeniería. Las demás referencias están en el cuaderno.

---

## 🧭 Semana 11 · Sprint 4: mejora del modelo con otro algoritmo y otra arquitectura
Rama `sprint4-semana11-mejora-modelo` · cuaderno [`notebooks/08_sprint4_semana11_mejora_modelo.ipynb`](notebooks/08_sprint4_semana11_mejora_modelo.ipynb)

El enunciado de la semana 11 pide mejorar el modelo con mejores datos, más ingeniería de atributos o más optimización de hiperparámetros. Si los modelos no mejoran, permite probar otro algoritmo u otra arquitectura. Los tres primeros caminos ya se recorrieron. Los atributos se probaron en la semana 5, las variantes de los datos (D0 a D3) en las semanas 6 y 7, y los hiperparámetros en las semanas 7 y 8. En la semana 8, la búsqueda de hiperparámetros no cambió el *test* (PR-AUC 0.8670 frente a 0.8671 de la configuración actual). Por ello, esta semana se probaron otro algoritmo y otra arquitectura. Se usaron los mismos datos, los mismos bloques y el mismo vocabulario.

### Diseño, fijado antes de correr
El diseño está en [`config/semana11_mejora.yaml`](config/semana11_mejora.yaml) y se registró en el *commit* 2aa27ee, antes de la corrida completa. La prueba del flujo, con un *fold* y una muestra de filas, corrió 39 segundos antes de ese *commit*, con los mismos parámetros, y su *log* también se publica. El diseño va en un archivo aparte para no tocar `config/config.yaml`, que lleva el prerregistro de la tesis.
- Referencia: la configuración actual de la tesis, es decir, D2 con A+B+C y regresión logística (C 1.0, pesos balanceados; A y B con 20 000 términos, frecuencia mínima 3 y TF-IDF sublineal). Es la del lote de la revisión ciega y la que usa la HE1. La ganadora de la semana 8 queda en la HE1 como análisis de sensibilidad, y también se compara con los experimentos.
- E1, otro algoritmo: NB-LR. La presencia de cada término de A y B se multiplica por la razón de log-conteos de Naive Bayes, calculada en las filas de entrenamiento de cada *fold* (Wang y Manning, 2012, pp. 90-91). El bloque C y la regresión, con C 1.0, son los de la referencia.
- E2, otra arquitectura: fusión tardía en dos etapas. La regresión con solo el texto da un puntaje fuera de *fold*, con 3 *folds* internos por paciente, y un *HistGradientBoostingClassifier* con valores fijos lo combina con el bloque C.

La evaluación es la de las semanas 5 a 8. Se usan los 5 *folds* del proyecto por paciente, con la semilla 42, solo en *train*, y la PR-AUC se mide en las epicrisis de validación sin etiqueta dudosa. La regla es la prerregistrada en la semana 7: al menos 4 de 5 *folds* mejores y una mejora media mayor que una desviación estándar de las diferencias por *fold*. La referencia reprodujo, *fold* por *fold*, la confirmación de la semana 8, con una diferencia máxima de 0.

El diseño fija que el *test* no se mide esta semana. La razón es que la HE1 se calcula en la partición de prueba, y su contraste, registrado en la Enmienda 8 (*commit* dc43b22), todavía no se ejecuta. Si un experimento cumpliera la regla, su *test* se mediría después de ese contraste.

### Resultados
Como se aprecia en la Tabla 18, ninguno de los dos experimentos superó a la referencia. La diferencia media de PR-AUC fue de -0.0009 en E2 y de -0.0490 en E1, y los dos quedaron por debajo en los 5 *folds*.

Tabla 18. Experimentos de la semana 11 frente a la referencia (5 *folds*, sin etiqueta dudosa)

| Modelo | PR-AUC media (desviación) | ROC-AUC media | Diferencia media de PR-AUC | Desviación de las diferencias | *Folds* por debajo | Cumple la regla |
|---|---|---|---|---|---|---|
| Referencia: logística A+B+C | 0.8534 (0.0041) | 0.8582 | | | | |
| E1: NB-LR | 0.8044 (0.0042) | 0.8037 | -0.0490 | 0.0013 | 5 de 5 | no |
| E2: fusión tardía | 0.8525 (0.0036) | 0.8575 | -0.0009 | 0.0008 | 5 de 5 | no |

Fuente: elaboración propia a partir de [`reportes/semana11_resultados.json`](reportes/semana11_resultados.json) y [`reportes/semana11_folds.csv`](reportes/semana11_folds.csv).

Figura 12. PR-AUC por *fold* de la referencia y de los dos experimentos

![PR-AUC por fold de la semana 11](reportes/figuras/fig_semana11_folds.png)

Fuente: elaboración propia a partir de [`reportes/semana11_folds.csv`](reportes/semana11_folds.csv).

En la Figura 12 se observa que las líneas de la referencia y de E2 casi se superponen, mientras que E1 queda unos 0.05 por debajo en todos los *folds*.

Frente a la ganadora de la semana 8 (C 1.87 · A 60 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí), la distancia es mayor. La diferencia media es de -0.0023 en E2 y de -0.0504 en E1, y los dos quedan por debajo en los 5 *folds*. El detalle está en la Tabla 4 del cuaderno.

La corrida tomó 23.2 minutos: 7.7 la referencia, 10.4 E1 y 4.9 E2. El resto corresponde a la carga y la preparación de los datos.

### Decisión y siguiente paso
- Ningún experimento cumple la regla, ni frente a la configuración actual ni frente a la ganadora de la semana 8. Por ello, no cambia ninguna configuración.
- El resultado de E1 vale para NB-LR con C 1.0 y sin normalizar, y no descarta otras versiones. La presencia multiplicada por r no se normaliza por el largo de la nota, a diferencia del TF-IDF de la referencia, y C fue el hiperparámetro de mayor importancia en la semana 8.
- Según la Enmienda 7, sección 2.5 (*commit* 93b96eb), ninguna mejora reemplaza un análisis registrado. Estos experimentos no cambian la configuración de la revisión ciega ni la de la HE1, y no usan la partición de prueba.

Se recomienda probar E1 con la presencia normalizada por fila y con C buscado en *folds* internos, como variante registrada antes de correr. La interpolación β no es prioridad, porque Wang y Manning (2012) informan que, en documentos largos, NBSVM rinde casi igual con β entre ¼ y 1 (p. 93). También se recomienda ampliar las epicrisis de entrenamiento, porque la curva de aprendizaje de la semana 8 todavía sube. Las nuevas deben quedar fuera de la partición de prueba y de las 98 931 epicrisis de pacientes fuera del corpus, de las que sale la revisión ciega. Por último, queda por probar un modelo neuronal, como un *transformer* preentrenado con textos clínicos.

### Cómo reproducir la semana 11
- Requisitos: los de la semana 8 y la caché de conteos de los 5 *folds* de confirmación en `data/interim/cache_hp/`, que arma `python src/experimentos_hp.py --solo-conteos`.
- Comando único: `python src/experimentos_semana11.py`. Con `--prueba` corre un *fold* con una muestra de filas y escribe en `data/interim/prueba_semana11/`.
- Los resultados publicados se obtuvieron con el *script* del *commit* 2aa27ee.

Referencias: Wang, S. y Manning, C. D. (2012). Baselines and bigrams: Simple, good sentiment and topic classification. En *Proceedings of the 50th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)* (pp. 90-94). https://aclanthology.org/P12-2018/ Las demás referencias están en el cuaderno.

---

## 🧭 Semana 12 · Sprint 5 (último *sprint*): análisis por subgrupos del modelo
Rama `sprint5-semana12-subgrupos` · cuaderno [`notebooks/09_sprint5_semana12_subgrupos.ipynb`](notebooks/09_sprint5_semana12_subgrupos.ipynb) · matriz de consistencia en [`entregables/semana12`](entregables/semana12/Matriz_consistencia_y_generalizacion_CarlosPerez.pdf)

El enunciado de la semana 12 pide “Mejoras del modelo (último sprint)” y “Última revisión de matriz de consistencia y operacionalización de variables”. La segunda parte es el PDF de `entregables/semana12`. Para la primera, se hizo un análisis por subgrupos (*slicing*), que el docente mencionó en la clase del 27-11-2026 como mejora del último *sprint*. En la semana 8, la regla adoptó una candidata por una mejora de 0.0014 en validación cruzada, pero en *test* la PR-AUC quedó igual (0.8670 frente a 0.8671). En la semana 11, los dos experimentos quedaron por debajo de la referencia. Además, una métrica global puede ocultar grupos de pacientes en los que el modelo falla. Por ello, primero se buscaron los subgrupos en los que el modelo discrimina peor, y después se probó una mejora dirigida a ellos (E3).

### Diseño, fijado antes de calcular
El diseño está en [`config/semana12_subgrupos.yaml`](config/semana12_subgrupos.yaml) y se registró con el *script* en el *commit* 7eae86a, antes de calcular cualquier métrica por subgrupo. Las tres pruebas cortas del flujo, con un *fold* y una muestra de filas, corrieron después de ese *commit* y no cambiaron el diseño. Las dos primeras se detuvieron porque la referencia y E3 sorteaban muestras distintas de filas, y el *commit* bb0cac9 corrigió solo la prueba corta. Los *logs* de las tres pruebas también se publican.
- Modelo: la referencia de la semana 11, es decir, D2 con A+B+C y regresión logística (C 1.0, pesos balanceados; A y B con 20 000 términos, frecuencia mínima 3 y TF-IDF sublineal). Cada epicrisis de *train* recibe el puntaje del *fold* en que fue validación.
- Subgrupos: servicio al ingreso, grupo de edad, decil del largo de la nota, época de codificación (CIE-9 o CIE-10), sexo y paso por UCI. Además, la familia del evento de las positivas, que es la naturaleza del código que dio la etiqueta, comparada con todas las negativas.
- Métrica principal: la ROC-AUC, que compara pares de una epicrisis con evento y una sin evento y no depende directamente de la prevalencia del subgrupo, con IC 95 % de 200 remuestreos de pacientes. También se informan la PR-AUC, la sensibilidad y la precisión con el corte de 0.5, salvo cuando dejarían deducir un conteo menor de 10.
- Mínimos: 200 epicrisis y 30 de cada clase por subgrupo, los del prerregistro de los estratos de la HE1; 30 positivas por familia. Los valores con menos de 50 epicrisis se agrupan, como en la Enmienda 8.
- Subgrupo débil: el límite superior del IC 95 % de su ROC-AUC queda por debajo de la ROC-AUC global.
- E3, solo si hay débiles: la misma referencia con peso 2 en las filas de entrenamiento de los subgrupos débiles y en las positivas de las familias débiles. Se decide con la regla de las semanas 7 y 8 en la PR-AUC global (al menos 4 de 5 *folds* mejores y una mejora media mayor que una desviación estándar de las diferencias).

El diseño fija que el *test* no se mide. Sus filas se descartan al cargar los datos, porque la partición de prueba es la de la HE1 y la de sus estratos. El análisis tampoco lee la revisión ciega.

### Resultados
La referencia reprodujo, *fold* por *fold*, la PR-AUC de la semana 11, con una diferencia máxima de 0. Con las 48 998 epicrisis de validación juntas, la ROC-AUC fue 0.8582 y la PR-AUC fue 0.8534. Como se aprecia en la Tabla 19, la diferencia más amplia se da entre servicios, de 0.9007 en TRAUM a 0.7808 en OMED. En la época de codificación la diferencia es menor, pero cada valor reúne a miles de epicrisis, y los intervalos de CIE-10 (0.9003) y CIE-9 (0.8400) no se tocan. La ROC-AUC también es menor con paso por UCI y en el grupo de 80 años o más. Entre hombres y mujeres la diferencia es pequeña.

Tabla 19. ROC-AUC de la referencia en subgrupos seleccionados (validación cruzada, sin etiqueta dudosa)

| Subgrupo | Epicrisis | Prevalencia | ROC-AUC (IC 95 %) | Sensibilidad con 0.5 |
|---|---|---|---|---|
| Global | 48 998 | 0.4864 | 0.8582 (0.8549 a 0.8615) | 0.7592 |
| Época CIE-10 | 13 910 | 0.5094 | 0.9003 (0.8953 a 0.9053) | 0.8192 |
| Época CIE-9 | 35 088 | 0.4773 | 0.8400 (0.8363 a 0.8438) | 0.7338 |
| Sin paso por UCI | 38 150 | 0.4414 | 0.8573 (0.8533 a 0.8606) | 0.7153 |
| Con paso por UCI | 10 848 | 0.6448 | 0.8298 (0.8211 a 0.8367) | 0.8650 |
| Edad de 18 a 44 años | 8 669 | 0.3563 | 0.8719 (0.8649 a 0.8804) | 0.6633 |
| Edad de 80 años o más | 8 156 | 0.5169 | 0.8400 (0.8320 a 0.8475) | 0.7728 |
| Servicio TRAUM (el más alto) | 556 | 0.4137 | 0.9007 (0.8774 a 0.9273) | 0.7391 |
| Servicio OMED (el más bajo) | 4 194 | 0.6927 | 0.7808 (0.7686 a 0.7967) | 0.8912 |

Fuente: elaboración propia a partir de [`reportes/semana12_subgrupos.csv`](reportes/semana12_subgrupos.csv) y [`reportes/semana12_resultados.json`](reportes/semana12_resultados.json). Los 36 subgrupos evaluables están en la Tabla 3 del cuaderno. Los códigos de servicio son los de `curr_service` en `hosp/services` de MIMIC-IV.

En la Figura 13 se observa que 28 de los 36 subgrupos quedan a la izquierda de la ROC-AUC global.

Figura 13. ROC-AUC de cada subgrupo evaluable, con su IC 95 % (en rojo, los débiles según el criterio del diseño)

![ROC-AUC por subgrupo](reportes/figuras/fig_semana12_subgrupos.png)

Fuente: elaboración propia a partir de [`reportes/semana12_subgrupos.csv`](reportes/semana12_subgrupos.csv).

Como se aprecia en la Tabla 20, entre las familias con más de 700 epicrisis con evento, Medicación tiene la ROC-AUC y la sensibilidad más bajas. Es la segunda familia más grande.

Tabla 20. Familias de evento, con sus epicrisis con evento frente a todas las negativas

| Familia | Con evento | ROC-AUC (IC 95 %) | Sensibilidad con 0.5 |
|---|---|---|---|
| Dispositivo médico | 948 | 0.9371 (0.9313 a 0.9434) | 0.9072 |
| Infección nosocomial | 788 | 0.9372 (0.9280 a 0.9446) | 0.9137 |
| Cuidado del paciente | 1 962 | 0.9080 (0.9017 a 0.9140) | 0.8593 |
| Procedimiento | 13 717 | 0.8761 (0.8727 a 0.8798) | 0.7949 |
| Medicación | 7 965 | 0.8173 (0.8120 a 0.8231) | 0.6768 |
| Sistema/Organización | 99 | 0.8167 (0.7642 a 0.8578) | 0.6667 |

Fuente: elaboración propia a partir de [`reportes/semana12_familias.csv`](reportes/semana12_familias.csv).

El criterio de “débil” marcó 16 de 36 subgrupos y 2 familias. En el paso por UCI quedan por debajo de la global los dos valores. La razón se deriva de la definición de la ROC-AUC, que es la proporción de pares de una epicrisis con evento y una sin evento bien ordenados por el puntaje. La global cuenta también los pares de epicrisis de subgrupos distintos. Si todos los valores de una variable quedan por debajo de la global, esos pares tienen que estar mejor ordenados que la global. En las cinco variables en que se pudo despejar, los pares entre subgrupos quedaron mejor ordenados que los de adentro (Tabla 6 del cuaderno). En ese caso, el criterio marca como débiles a muchos subgrupos, aunque dentro de ellos el modelo funcione de forma parecida. Las familias no tienen ese problema, porque todas se comparan con las mismas negativas.

Con ese criterio, E3 puso peso 2 en 47 791 de las 48 998 filas de entrenamiento (97.5 %), y no resultó una mejora dirigida. E3 quedó por debajo de la referencia en 5 de 5 *folds*, con una diferencia media de PR-AUC de -0.0013 (desviación 0.0006), y no cumple la regla.

### Decisión y siguiente paso
- E3 no cumple la regla y no cambia ninguna configuración. Según la Enmienda 7, sección 2.5 (*commit* 93b96eb), ninguna mejora reemplaza un análisis registrado. Este análisis no usa la partición de prueba ni la revisión ciega, y no reemplaza a los estratos de la HE1.
- Las debilidades más claras son la época CIE-9, el paso por UCI y la familia Medicación. Las tres reúnen más de 1 000 epicrisis y su intervalo queda por debajo del de los otros valores grandes de su variable.
- Para la época CIE-9 hay dos explicaciones posibles, y ninguna se probó. Una es la etiqueta, porque en CIE-9 dan etiqueta las familias completas de códigos y en CIE-10 solo una lista de ellos. La otra es que la evaluación común filtra distinto en cada época. Las negativas dudosas solo se dan en CIE-10, y las positivas dudosas por úlcera, solo en CIE-9.
- Limitaciones: el criterio depende del tamaño del subgrupo, son 42 intervalos sin ajuste por comparaciones múltiples, y los subgrupos débiles se eligieron con los mismos *folds* en que se midió E3 (el detalle está en el cuaderno).

Se recomienda registrar, antes de correr, un criterio que compare cada subgrupo con los otros valores de su misma variable, y no con la ROC-AUC global. También se recomienda una mejora dirigida a esas debilidades, con los subgrupos elegidos en unos *folds* y la mejora medida en otros.

### Cómo reproducir la semana 12
- Requisitos: los de la semana 11 y la caché de conteos de los 5 *folds* de confirmación en `data/interim/cache_hp/`, que arma `python src/experimentos_hp.py --solo-conteos`.
- Comando único: `python src/analisis_subgrupos_semana12.py`. Con `--prueba` corre un *fold* con una muestra de filas y escribe en `data/interim/prueba_semana12/`.
- La corrida completa tomó 14.1 minutos. Después se corrigió lo que se publica, sin cambiar el cálculo, y las salidas se generaron de nuevo con los mismos puntajes fuera de *fold*. Los resultados publicados se obtuvieron con el *script* del *commit* d4fc158.

---

## 🧭 Semana 13 · Avance del *sprint*: *slices* problemáticos, causa probable y plan de mitigación

La lámina “Avances siguiente semana” de la clase del 04-12-2026 pide “Seguir mejorando el sprint 4.”, “Descubrir 2-5 slices
problemáticos (métrica + IC + tamaño).”, “Causa probable, con evidencia.” y “Plan de mitigación.”. El trabajo está en la rama
`sprint5-semana13-slices`, que sale de la rama de la semana 12.

La parte “Seguir mejorando el sprint 4” se atiende con la mitigación E4, que se corrió, y con el plan de mitigación, que queda escrito.
En la misma clase, el docente sugirió actuar primero sobre unos pocos grupos, los más débiles, y entre ellos nombró el paso por UCI.
Por eso se añadió, después de los resultados, un E4 para ese grupo. Va aparte y rotulado como añadido.

Para la tesis es un análisis no prerregistrado, que se informa aparte (Enmienda 7, sección 2.5). No cambia el modelo de la HE1 ni el
del lote de la revisión ciega, no usa el *test* y no lee la revisión ciega.

### Diseño, fijado antes de calcular

El diseño se registró en `config/semana13_slices.yaml` y `src/slices_semana13.py` antes de calcular (*commit* 74815ac). La prueba corta
mostró que un *slice* sin brecha puntual podía quedar como problemático, y se corrigió en 0a66ef1. En la corrida completa los
42 candidatos tienen brecha puntual (42 de 42), así que esa corrección no
cambió la selección. El registro de esa primera prueba se borró. Sí se guardó el de la segunda (`logs/slices_semana13_prueba_20261204_200757.log`), que se corrió con la
corrección ya escrita y antes de guardarla en 0a66ef1. El archivo del diseño no cambió. La elección no es ciega, porque ya se conocían los resultados de la
semana 12.

El diseño corrige el criterio de “débil” de la semana 12. Allí cada subgrupo se comparaba con la ROC-AUC global, que cuenta los pares
entre subgrupos. Aquí cada *slice* se compara con los demás valores de su misma variable. La brecha es la ROC-AUC del *slice* menos el
promedio de las ROC-AUC de los demás valores, ponderado por su tamaño. Así, ningún lado de la comparación cuenta pares entre valores.

En las familias de evento, la ROC-AUC de cada familia es la de sus positivas frente a todas las negativas. El IC 95 % de la brecha sale
de 200 remuestreos de pacientes. Un *slice* es problemático si el límite superior de ese IC queda bajo 0, y se eligen hasta 5, los de
brecha más negativa, porque la lámina pide de 2 a 5.

En cada *slice* elegido se midieron cuatro posibles causas, con el mismo procedimiento:
1) C1, composición: la brecha dentro de los estratos de época, paso por UCI, grupo de edad, sexo y quintil del largo de la nota.
2) C2, cambio de distribución: índice de estabilidad poblacional (PSI) y estadístico de Kolmogorov-Smirnov (KS) del puntaje y del
   largo de la nota, frente a los demás valores.
3) C3, ruido de la etiqueta: la proporción de etiquetas dudosas en *train*.
4) C4, señal propia: un modelo entrenado solo con el *slice*, frente a otro del mismo tamaño tomado al azar.

La mitigación E4 puntúa el *slice* con su modelo propio y el resto con la referencia. Se decide con la regla de las semanas 7, 8 y 12
(4 de 5 *folds* mejores y una desviación) en la PR-AUC global. La época no se usa como predictor, porque sale de la codificación de
diagnósticos.

Tres detalles de ejecución no están escritos en el archivo del diseño. La semilla de C4 es [42, *fold*, posición del *slice* entre los
subgrupos elegidos], con OMED en la posición 0, CIE-9 en la 1 y CSURG en la 2. En C1,
un valor de comparación que no cumple los mínimos dentro de un estrato se descarta. En las familias, el promedio de C1 se pondera por
sus positivas.

Los puntajes de la referencia son los de la semana 12, y reproducen su PR-AUC y su ROC-AUC en los 5 *folds* con una diferencia de 0.
La ROC-AUC de cada *slice* coincide con la de la semana 12.

La corrida completa se repitió después de los controles de la primera auditoría (*commit* d56f57b). Se añadió el campo
`pr_auc_referencia_mismas_filas` en `reportes/semana13_folds.csv` y en `reportes/semana13_resultados.json`. En este último también
cambiaron la fecha de generación y la duración de la corrida. Las tablas de *slices* y de causas quedaron idénticas, y también las
diferencias de E4 por *fold*.

### *Slices* problemáticos

Como se aprecia en la Tabla 21, 9 de los 42 candidatos son problemáticos, y se eligieron los 5 de brecha
más negativa. La mayor es la del servicio OMED (-0.0692), seguida de la familia Medicación (-0.0681) y de la época
CIE-9 (-0.0603). La familia Sistema/Organización tiene solo 99 positivas, y su IC va de -0.0923
a -0.0060.

Tabla 21. *Slices* problemáticos elegidos (validación cruzada, 48 998 epicrisis sin etiqueta dudosa)

| *Slice* | Tamaño | ROC-AUC (IC 95 %) | ROC-AUC de los demás valores | Brecha (IC 95 %) | Sensibilidad |
|---|---|---|---|---|---|
| Servicio OMED | 4 194 epicrisis | 0.7808 (0.7686 a 0.7967) | 0.8500 | -0.0692 (-0.0851 a -0.0545) | 0.8912 |
| Familia Medicación | 7 965 positivas | 0.8173 (0.8120 a 0.8231) | 0.8854 | -0.0681 (-0.0736 a -0.0624) | 0.6768 |
| Época CIE-9 | 35 088 epicrisis | 0.8400 (0.8363 a 0.8438) | 0.9003 | -0.0603 (-0.0664 a -0.0540) | 0.7338 |
| Servicio CSURG | 1 350 epicrisis | 0.7957 (0.7741 a 0.8211) | 0.8455 | -0.0497 (-0.0727 a -0.0228) | 0.8288 |
| Familia Sistema/Organización | 99 positivas | 0.8167 (0.7642 a 0.8578) | 0.8643 | -0.0476 (-0.0923 a -0.0060) | 0.6667 |

Fuente: elaboración propia a partir de `reportes/semana13_slices.csv`. La ROC-AUC del *slice* y su IC son los de la semana 12
(`reportes/semana12_subgrupos.csv` y `reportes/semana12_familias.csv`). En las familias, el tamaño son sus positivas, y la ROC-AUC
es la de sus positivas frente a todas las negativas, y su sensibilidad también sale de `reportes/semana12_familias.csv`. Sensibilidad
con el corte de 0.5.

En la Figura 14 se observa la brecha de los 42 candidatos. Con el criterio nuevo quedan 7 de los 36 subgrupos
como problemáticos, frente a 16 con el de la semana 12. Cuatro problemáticos no entraron entre los 5:
Servicio TSURG (-0.0422), Con paso por UCI (-0.0275), Edad de 80 o más años (-0.0176), Decil 4 del largo (-0.0128).

![Brecha de cada slice](reportes/figuras/fig_semana13_slices.png)

Figura 14. Brecha de ROC-AUC de cada candidato frente a los demás valores de su variable, con IC 95 %

Fuente: elaboración propia a partir de `reportes/semana13_slices.csv`.

### Causa probable, con evidencia

La Tabla 22 reúne las cuatro mediciones de cada *slice*. La causa probable de cada uno se lee en las mediciones que se apartan de lo
demás. Si ninguna se aparta, la causa queda sin determinar.

Tabla 22. Mediciones de causa en los cinco *slices* elegidos

| Medición | OMED | Medicación | CIE-9 | CSURG | Sistema/Organización |
|---|---|---|---|---|---|
| Brecha | -0.0692 | -0.0681 | -0.0603 | -0.0497 | -0.0476 |
| C1: brecha dentro de los estratos, de la más negativa a la más cercana a 0 | -0.0726 a -0.0642 | -0.0939 a -0.0656 | -0.0603 a -0.0476 | -0.0505 a -0.0304 | -0.0819 a -0.0076 |
| C1: variable con la brecha más cercana a 0 (proporción del *slice* que entra) | quintil del largo (100.00 %) | paso por UCI (100.00 %) | quintil del largo (100.00 %) | paso por UCI (100.00 %) | quintil del largo (37.37 %) |
| C2: mediana del puntaje en negativas (*slice* / demás) | 0.5481 / 0.2353 | No aplica | 0.2532 / 0.2306 | 0.4577 / 0.2420 | No aplica |
| C2: PSI / KS del puntaje en negativas | 1.2650 / 0.4381 | No aplica | 0.0118 / 0.0434 | 1.3211 / 0.4119 | No aplica |
| C2: mediana del puntaje en positivas (*slice* / demás) | 0.8234 / 0.7348 | 0.6678 / 0.7840 | 0.7203 / 0.8148 | 0.7224 / 0.7503 | 0.7241 / 0.7487 |
| C2: PSI / KS del puntaje en positivas | 0.2103 / 0.1664 | 0.1418 / 0.1485 | 0.1116 / 0.1385 | 0.1511 / 0.0956 | 0.1744 / 0.1064 |
| C2: PSI / KS del largo de la nota | 0.1269 / 0.1408 | 0.0915 / 0.1138 | 0.0927 / 0.1196 | 0.3313 / 0.1805 | 0.2317 / 0.1145 |
| C2: prevalencia (*slice* / demás) | 0.6927 / 0.4675 | No aplica | 0.4773 / 0.5094 | 0.6015 / 0.4835 | No aplica |
| C3: etiquetas dudosas en *train* (*slice* / demás) | 2.67 % / 13.21 % | no se publica / 28.42 % | 12.06 % / 13.15 % | 1.60 % / 12.67 % | no se publica / 20.97 % |
| C4: modelo propio menos modelo de igual tamaño (IC 95 %) | 0.0481 (0.0329 a 0.0593) | No aplica | 0.0047 (0.0033 a 0.0060) | 0.0808 (0.0536 a 0.1090) | No aplica |
| C4: modelo propio menos referencia (IC 95 %) | -0.0122 (-0.0243 a -0.0041) | No aplica | -0.0021 (-0.0029 a -0.0011) | -0.0261 (-0.0443 a -0.0077) | No aplica |

Fuente: elaboración propia a partir de `reportes/semana13_causas.csv`. Las etiquetas dudosas son las del EDA de la semana 4
(`src/variantes_datos.py`). En las familias, la proporción de dudosas no se publica, porque dejaría deducir un conteo menor de 10, y la
prevalencia no aplica, porque el *slice* de una familia son solo sus positivas. C4 solo se mide en subgrupos, porque la familia se conoce solo en las
positivas.

Las lecturas de causa que siguen son derivaciones. Cada una nombra sus premisas, que son cifras de la Tabla 22 o de otros archivos de
`reportes/` que se citan, y el paso que las une. El porqué de fondo queda como hipótesis.

Servicio OMED. La brecha se mantiene dentro de los estratos de las cinco variables (de -0.0726 a -0.0642), de modo que la
composición por esas variables no la explica. Dentro de OMED, la mediana del puntaje de las positivas (0.8234) y la de las
negativas (0.5481) están a 0.2753 de distancia, frente a 0.4995 en los demás
servicios. La distancia se acorta sobre todo por las negativas, cuya mediana sube de 0.2353 a
0.5481 (PSI 1.2650). Además, OMED tiene más epicrisis con evento que los
demás servicios (0.6927 frente a 0.4675).

El paso de la derivación es este. La ROC-AUC cuenta los pares de una positiva y una negativa bien ordenados. Si las negativas se acercan
a las positivas, hay más pares mal ordenados y la ROC-AUC baja. Por qué el modelo da puntajes altos a las negativas de OMED queda como
hipótesis. Puede ser un texto parecido al de las epicrisis con evento, o un evento que ocurrió y no se codificó. El modelo propio supera
al de igual tamaño, pero queda bajo la referencia.

Servicio CSURG. Pasa lo mismo que en OMED. La distancia entre las medianas de positivas y negativas es 0.2647, frente a
0.5083 en los demás servicios, y la mediana de las negativas sube de 0.2420 a
0.4577 (PSI 1.3211). Su prevalencia es 0.6015, frente
a 0.4835. Dentro de los estratos de paso por UCI, la brecha baja de -0.0497 a
-0.0304. Este último es un valor puntual, sin IC, de modo que solo sugiere que el paso por UCI
explica una parte. Su nota es la que más cambia de largo entre los cinco *slices* (PSI 0.3313).

Época CIE-9. La brecha se mantiene dentro de todos los estratos, y baja más dentro de los quintiles del largo (de -0.0603 a
-0.0476). Las negativas casi no cambian (PSI 0.0118). Las positivas,
en cambio, reciben puntajes más bajos (mediana 0.7203 frente a 0.8148),
y la sensibilidad baja a 0.7338, frente a 0.8192 en CIE-10. Las etiquetas dudosas son algo menos frecuentes que
en CIE-10. El modelo propio supera por poco al de igual tamaño (0.0047, IC
0.0033 a 0.0060). Aquí esa comparación separa poco. La época CIE-9 reúne el
71.61 % de las filas evaluadas, así que se espera que una muestra al azar del mismo tamaño también sea
CIE-9 en una proporción parecida. Se deriva que la brecha viene de las positivas, que se reconocen peor en el texto. El porqué queda
como hipótesis.

Una explicación posible de esa causa, que queda por medir, está en cómo se arma la etiqueta. Según el paso 1 de `src/preprocesado.py`,
las positivas reúnen tres fuentes: los códigos A1, las equivalencias CIE-10-CM y las familias CIE-9 de las hospitalizaciones de esa
época. La naturaleza de estas últimas se asigna con una tabla de familias (`MAPA_CIE9`). Si esa vía incluye códigos cuyo evento la
epicrisis describe poco, sus positivas tendrían puntajes más bajos.

Familia Medicación. La brecha se mantiene dentro de todos los estratos, y crece dentro de los quintiles del largo
(-0.0939). En una familia, la brecha solo puede venir de sus positivas, porque las negativas son
las mismas para todas las familias. Por eso, que sus positivas tengan puntajes más bajos (mediana 0.6678
frente a 0.7840) describe la brecha, pero no la explica. Su sensibilidad es
0.6768. Que el texto de los eventos de medicación dé menos señal al modelo queda como hipótesis. En
la semana 12, el repeso E3 no mejoró a esta familia. Su ROC-AUC bajó de 0.8173 a
0.8156 (`reportes/semana12_resultados.json`).

Familia Sistema/Organización. Tiene 99 positivas. Dentro de los quintiles del largo la brecha casi desaparece
(-0.0076), pero en ese cálculo entra solo el 37.37 % de sus
positivas. Con tan pocas positivas, la causa queda sin determinar.

La medición C3 no puede explicar la brecha, por construcción. En D2, las filas con etiqueta dudosa no entrenan el modelo
(`src/variantes_datos.py`, función `filas_de_entrenamiento`). Tampoco se evalúan, porque la máscara `comun` de `src/slices_semana13.py`
las deja fuera, como registra el protocolo de `reportes/semana13_resultados.json`. C3 solo describe dónde se concentran. En OMED, CSURG y
CIE-9 son menos
frecuentes que en los demás valores. Además, la proporción mezcla positivas y negativas, y el IC de Wilson no toma en cuenta que un
paciente aporta varias epicrisis. Esto no descarta otro tipo de ruido, como un evento que ocurrió y no se codificó.

### Mitigación y plan

Como se aprecia en la Tabla 23, se corrieron 2 experimentos E4, uno en OMED y otro en CSURG. Ninguno cumple la regla.
En los dos, la ROC-AUC del propio *slice* baja con su modelo propio. La época CIE-9 no tuvo E4, porque la época no puede ser predictor.
Se mantiene la referencia y no cambia ninguna configuración.

Tabla 23. Mitigación E4: modelo propio del *slice*, decidido con la regla de las semanas 7, 8 y 12

| Experimento | Diferencia media de PR-AUC con la referencia | *Folds* mejores | Regla | ROC-AUC del *slice*: referencia y E4 | PR-AUC global con E4 |
|---|---|---|---|---|---|
| E4 en OMED | -0.0026 | 0 de 5 | No cumple | 0.7808 y 0.7686 | 0.8508 |
| E4 en CIE-9 | No se corrió, porque la época sale de la codificación de diagnósticos y no puede ser predictor | | | | |
| E4 en CSURG | -0.0007 | 1 de 5 | No cumple | 0.7957 y 0.7696 | 0.8527 |
| E4 en las familias | No se corrió, porque la familia se conoce solo en las positivas y no sirve para elegir el modelo de una epicrisis nueva | | | | |

Fuente: elaboración propia a partir de `reportes/semana13_resultados.json` y `reportes/semana13_folds.csv`. La PR-AUC global de la
referencia es 0.8534 (`reportes/semana12_resultados.json`). La media de E4 se calcula con las diferencias por *fold* sin redondear de `reportes/semana13_folds.csv`.

De C4 se deriva una lectura de E4. En OMED y CSURG, el modelo propio supera al de igual tamaño, de modo que esos servicios tienen señal
propia. Aun así, queda bajo la referencia, que aprende de todos los servicios. Con estos datos, tener más epicrisis parece pesar más que
especializar el modelo. Es una lectura de dos mediciones, no una prueba.

El plan de mitigación queda así, sin correrlo en este avance:
1) OMED y CSURG. Leer una muestra aleatoria de sus negativas con puntaje de 0.5 o más, con el tamaño fijado antes de leer. El fin es
   separar dos explicaciones: texto que se parece a un evento sin serlo, o un evento que ocurrió y no se codificó. Si predomina la
   segunda, es ruido de la etiqueta y se corrige en los datos. Si predomina la primera, se prueba dar más peso a esas negativas, con
   la regla. La lectura la hace el investigador y no se publica texto de las epicrisis.
2) Época CIE-9. Medir la ROC-AUC y la sensibilidad según la fuente de cada positiva (A1, equivalencias CIE-10-CM o familias CIE-9).
   Si las positivas de una familia CIE-9 tienen puntajes bajos, se revisa su equivalencia. La época no entra al modelo.
3) Familia Medicación. Medir la sensibilidad por código de origen dentro de la familia, para ubicar los eventos que el texto describe
   poco. El repeso de la semana 12 (E3), que incluía a esta familia, no cumplió la regla, así que dar más peso no basta.
4) Familia Sistema/Organización. No se propone una acción con 99 positivas. Se vuelve a medir si el corpus crece.

### Añadido a sugerencia del docente: paso por UCI

En la clase del 04-12-2026, el docente revisó la tabla de subgrupos de la semana 12 y sugirió actuar primero sobre unos pocos grupos,
los más débiles. Según la transcripción automática del audio de la clase, nombró el servicio OMED, el psiquiátrico (PSYCH), uno que la
transcripción no permite identificar (“al sur”) y el paso por UCI (“UCC” en la transcripción).

El añadido exige que el *slice* sea problemático con el criterio de este avance y que haya quedado fuera de los 5 elegidos
(`config/semana13_adicional.yaml` y `src/slices_semana13.py`). Entre los grupos nombrados, solo el paso por UCI cumple las dos
condiciones, con una brecha de -0.0275. OMED ya está entre los 5. PSYCH no es problemático, porque el IC de su brecha va de
-0.0796 a 0.0100 y cruza el 0. El servicio que la transcripción da como “al sur” no se puede
identificar. Entre los servicios quirúrgicos, CSURG ya está entre los 5, y NSURG, PSURG, SURG y VSURG no son
problemáticos. TSURG sí es problemático y quedó fuera (-0.0422), pero no se añadió, porque la transcripción no permite saber
si el docente lo nombró.

Al paso por UCI se le aplicó el mismo procedimiento: las causas C1 a C4 y un E4 con la misma regla. El añadido se registró en
`config/semana13_adicional.yaml` (*commit* b0e47bb) después de conocer los resultados de este avance, así que no es ciego. Escribe en
archivos aparte, y las salidas registradas no cambiaron. La brecha y su IC son los ya publicados.

Ese archivo dice que se escribió antes de calcular cualquier cifra del añadido, y la frase no es exacta. La segunda prueba corta del
diseño, con un *fold* y una muestra de filas, ya había elegido el paso por UCI y corrido su E4 (`logs/slices_semana13_prueba_20261204_200757.log`). En esa muestra, la
brecha fue -0.0451 y la diferencia de PR-AUC del E4, -0.0100, que no cumple la regla. La frase vale para la corrida
completa, no para esa prueba.

Tabla 24. Añadido a sugerencia del docente: causas y E4 en las epicrisis con paso por UCI

| Medición | Con paso por UCI |
|---|---|
| Tamaño | 10 848 epicrisis |
| ROC-AUC del *slice* y de los demás valores | 0.8298 y 0.8573 |
| Brecha (IC 95 %) | -0.0275 (-0.0364 a -0.0185) |
| C1: brecha dentro de los estratos | de -0.0424 a -0.0259 |
| C2: mediana del puntaje en negativas (*slice* / demás) | 0.4304 / 0.2205 |
| C2: PSI / KS del puntaje en negativas | 0.5893 / 0.3125 |
| C2: mediana del puntaje en positivas (*slice* / demás) | 0.8264 / 0.7112 |
| C2: PSI / KS del puntaje en positivas | 0.2265 / 0.1719 |
| C2: PSI / KS del largo de la nota | 0.3121 / 0.2168 |
| C2: prevalencia (*slice* / demás) | 0.6448 / 0.4414 |
| C3: etiquetas dudosas en *train* (*slice* / demás) | 10.53 % / 12.88 % |
| C4: modelo propio menos modelo de igual tamaño (IC 95 %) | 0.0132 (0.0083 a 0.0175) |
| C4: modelo propio menos referencia (IC 95 %) | -0.0150 (-0.0191 a -0.0110) |
| E4: diferencia media de PR-AUC con la referencia | -0.0054, con 0 de 5 *folds* mejores. No cumple la regla |
| E4: ROC-AUC del *slice*, referencia y E4 | 0.8298 y 0.8148 |

Fuente: elaboración propia a partir de `reportes/semana13_slices.csv`, `reportes/semana13_adicional_causas.csv` y
`reportes/semana13_adicional_resultados.json`.

Como se aprecia en la Tabla 24, el paso por UCI repite lo que se vio en OMED y CSURG. La brecha se mantiene dentro de los estratos de
las demás variables, de modo que la composición por esas variables no la explica. Dentro de los quintiles del largo, incluso se hace
más negativa (-0.0424). Las negativas reciben puntajes más altos que en las epicrisis sin paso por UCI (mediana
0.4304 frente a 0.2205). Las positivas también suben (mediana
0.8264 frente a 0.7112), pero suben menos que las negativas (0.1152
frente a 0.2099).
Por eso la distancia entre las medianas de positivas y negativas se acorta en 0.0947, de 0.4907 a 0.3960. Por la
derivación ya descrita para OMED, eso deja más pares mal ordenados. Por qué esas negativas reciben puntajes altos queda como hipótesis.

El E4 no cumple la regla. Quedó por debajo de la referencia en los 5 *folds*, y la ROC-AUC del propio *slice* bajó de
0.8298 a 0.8148. Se mantiene la referencia. El plan de mitigación 1), la lectura de
una muestra de negativas con puntaje alto, se extiende al paso por UCI.

### Limitaciones

1) La elección de los *slices* no es ciega, porque se conocían los resultados de la semana 12. El añadido del paso por UCI se decidió
   después de ver los resultados de este avance.
2) Se compararon 42 candidatos, cada uno con su IC 95 %. Los intervalos no son simultáneos, así que, por azar, alguno
   podría quedar como problemático sin serlo. El riesgo es mayor en los *slices* pequeños.
3) Cada límite del IC sale de 200 remuestreos, es decir, de unos 5 valores en cada cola. Dos casos quedan al borde: el decil 4 del
   largo (límite superior -0.0005) y la familia Sistema/Organización (-0.0060). Además, Sistema/Organización
   entra entre los 5 por delante de TSURG por solo 0.0054 de brecha.
4) Al elegir los de brecha más negativa, la brecha de los elegidos tiende a exagerarse.
5) El IC solo remuestrea pacientes con los puntajes fijos. No incluye la variación de volver a entrenar el modelo.
6) No se midió cuánto se superponen los *slices*. Por ejemplo, OMED y Medicación pueden compartir epicrisis, y el paso por UCI puede
   coincidir con OMED y CSURG. C1 muestra que las brechas de OMED y Medicación se mantienen dentro de los estratos de época, pero no
   separa una de otra. Además, C1 no estratifica por servicio, así que no separa la brecha del paso por UCI de la de esos servicios.
7) C4 tiene sus propios límites. En CIE-9, que reúne la mayor parte de las filas, separa poco. El modelo propio y el de igual tamaño
   no tienen la misma mezcla de clases. El vocabulario se ajustó con todo el *fold*, hay un solo sorteo por *fold* y C queda fijo en 1.0.
8) E4 junta en un mismo orden puntajes de dos modelos con calibraciones distintas. Eso afecta la PR-AUC global, pero no la ROC-AUC
   del propio *slice*.
9) Una positiva con eventos de varias familias cuenta en todas ellas, lo que tiende a acercar a 0 la brecha de las familias.
10) El PSI y el KS se leen comparando *slices*, sin un umbral, porque no se tiene una fuente que lo fije para este uso.
11) En C2, “los demás” reúne todos los otros valores de la variable. Sus medianas mezclan epicrisis de valores distintos, mientras que
    la brecha nunca compara pares entre valores. Por eso la distancia entre medianas es una aproximación descriptiva, no la medida de
    la brecha.
12) La causa probable es una lectura de las mediciones, no una prueba de causalidad. Las explicaciones del plan quedan por medir.
13) Todo es validación cruzada en *train*. El *test* no se midió.

### Cómo reproducir la semana 13

```bash
python src/slices_semana13.py            # unos 14 minutos; usa las cachés de la semana 12
python src/slices_semana13.py --prueba   # un fold y una muestra de filas
python src/slices_semana13.py --adicional  # el añadido del paso por UCI (config/semana13_adicional.yaml)
```

Requisitos: el `.env`, `data/processed/dataset.parquet`, las cachés de dominio y de variantes, las matrices de
`data/interim/cache_hp/` y los puntajes fuera de *fold* de la semana 12 (`data/interim/semana12_oof_referencia.npz`), que deja
`python src/analisis_subgrupos_semana12.py`.

---

## 🧭 Semana 13 · Experimento obligatorio del último *sprint*: ablación por grupos de atributos

Rama `sprint5-semana13-ablacion` · documento [`entregables/semana13/Experimentos_sprint_final_CarlosPerez.md`](entregables/semana13/Experimentos_sprint_final_CarlosPerez.md) · cuaderno
[`notebooks/11_sprint5_semana13_ablacion.ipynb`](notebooks/11_sprint5_semana13_ablacion.ipynb)

El “Catálogo de experimentos del último Sprint” pide un experimento obligatorio, comparado con la mejor configuración estable, y
documentarlo en un archivo Markdown del repositorio. Se eligió la ablación por grupos de variables, que el catálogo recomienda para datos
tabulares. Cada variante retira un componente de la configuración actual (D2 con A+B+C) y se reentrena en los mismos 5 *folds*, sin
*test*. El diseño se guardó antes de calcular (*commit* f1ec803) en `config/semana13_ablacion.yaml`.

Tabla 25. Ablación por grupos de atributos: diferencia con la referencia (5 *folds*, 48 998 epicrisis sin etiqueta dudosa)

| Variante | PR-AUC | Diferencia de PR-AUC (IC 95 %) | Diferencia de ROC-AUC (IC 95 %) | *Folds* en que baja la PR-AUC | Lectura con la regla |
|---|---|---|---|---|---|
| Referencia (A+B+C) | 0.8534 | | | | |
| Sin A | 0.8323 | -0.0211 (-0.0226 a -0.0199) | -0.0192 (-0.0204 a -0.0181) | 5 de 5 | Aporta |
| Sin B | 0.8505 | -0.0030 (-0.0039 a -0.0021) | -0.0023 (-0.0031 a -0.0015) | 5 de 5 | Aporta |
| Sin C | 0.8467 | -0.0067 (-0.0080 a -0.0056) | -0.0054 (-0.0064 a -0.0043) | 5 de 5 | Aporta |
| Sin texto (solo C) | 0.7609 | -0.0925 (-0.0960 a -0.0887) | -0.0881 (-0.0913 a -0.0848) | 5 de 5 | Aporta |
| C sin largo de la nota | 0.8535 | +0.0001 (-0.0001 a +0.0002) | 0.0000 (-0.0001 a +0.0001) | 1 de 5 | Sin diferencia según la regla |
| C sin paciente | 0.8533 | -0.0002 (-0.0005 a +0.0001) | -0.0002 (-0.0004 a +0.0001) | 4 de 5 | Sin diferencia según la regla |
| C sin servicio | 0.8533 | -0.0001 (-0.0005 a +0.0002) | -0.0001 (-0.0004 a +0.0002) | 3 de 5 | Sin diferencia según la regla |
| C sin hospitalización | 0.8520 | -0.0014 (-0.0019 a -0.0009) | -0.0012 (-0.0016 a -0.0007) | 5 de 5 | Aporta |
| C sin atención | 0.8525 | -0.0009 (-0.0014 a -0.0005) | -0.0006 (-0.0010 a -0.0003) | 5 de 5 | Aporta |

Fuente: elaboración propia a partir de [`reportes/semana13_ablacion.csv`](reportes/semana13_ablacion.csv) y
[`reportes/semana13_ablacion_folds.csv`](reportes/semana13_ablacion_folds.csv). La diferencia es la variante menos la referencia. Las
diferencias se calculan con los valores sin redondear, de modo que pueden no coincidir con la resta de las PR-AUC de la tabla. ‘Aporta’
quiere decir que, al retirar el componente, la PR-AUC baja en al menos 4 de los 5 *folds*. Además, la caída media debe superar una
desviación estándar de las diferencias por *fold* (regla de las semanas 7, 8 y 12).

Figura 15. Diferencia de PR-AUC de cada variante con la referencia, con su IC 95 % y el valor de cada *fold*

![Ablación por grupos de atributos](reportes/figuras/fig_semana13_ablacion.png)

Fuente: elaboración propia a partir de [`reportes/semana13_ablacion.csv`](reportes/semana13_ablacion.csv) y
[`reportes/semana13_ablacion_folds.csv`](reportes/semana13_ablacion_folds.csv). En la figura, ‘Sin C (dominio)’ es la variante ‘Sin C’ de la Tabla 25. El README llama de dominio al bloque C desde la semana 5, y esta sección lo llama de contexto. A esta escala, las diferencias de los grupos de C casi no se ven. Sus cifras están en la Tabla 25.

Como se aprecia en la Tabla 25 y en la Figura 15, retirar todo el texto es lo que más resta (-0.0925 de
PR-AUC). Entre los bloques, aportan según la regla las palabras sueltas (-0.0211), el contexto
(-0.0067) y los bigramas (-0.0030).

En la Tabla 25 se observa también que, dentro del contexto, aportan según la regla los grupos hospitalización y atención, con caídas
pequeñas. Paciente, servicio y largo de la nota no se distinguen de la referencia uno por uno.

Ninguna variante supera a la referencia, y la configuración no cambia. Aunque alguna la superara, se guardaría aparte, sin reemplazar lo
registrado (Enmienda 7, sección 2.5).

El documento de la semana añade la lectura de los resultados y las conclusiones actualizadas. También presenta como segundo experimento,
opcional, la comparación con LinearSVC de la rama `sprint5-logistica-vs-linearsvc`. Resume el análisis de errores y *slicing*, con los
falsos positivos y negativos por *slice* y los servicios chicos que el criterio no marca. Además, da las ideas de mejora, el dato para
el plan de despliegue y los límites.

- Comando único: `python src/ablacion_semana13.py` (unos 41 minutos en CPU). Con `--prueba` corre un *fold*, dos variantes y
  6 000 filas de entrenamiento, y escribe en `data/interim/prueba_ablacion13/`.

---

## 📌 Roadmap
Las tareas, con responsable y plazo, están en los [issues](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/issues) y [milestones](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/milestones).
- [x] Semana 1 → Diagnóstico, estructura del repositorio y plan del Sprint 1.
- [x] Semana 2 → Ingesta + preprocesamiento + logging (entregable de diseño del pipeline: 18/20).
- [x] Semana 3 → EDA + baseline + demo interna (entregable del repositorio: 20/20).
- [x] Semana 4 → EDA reproducible con log automático (`src/eda.py`) en la rama `sprint1-eda`: variables de la hospitalización, texto y eventos del Anexo 02.
- [x] Semana 5 → Feature engineering en la rama `sprint2-feature-engineering`: ablación A, A+B, A+C y A+B+C con validación cruzada por paciente; se adopta A+B+C (PR-AUC 0.8732 en validación cruzada y 0.8830 en test).
- [x] Semana 6 → Cierre del Sprint 2: variantes de los datos (D0, D1, D2) y diagnósticos; se adopta D2 con A+B+C (PR-AUC 0.8534 frente a 0.8431 de D0 en validación cruzada, sobre las mismas filas).
- [x] Semana 7 → Sprint 3, búsqueda de hiperparámetros aleatoria y bayesiana (Optuna) en la rama `sprint3-hiperparametros`: ninguna configuración supera a la actual y, por la regla prerregistrada, se mantiene D2 con A+B+C (PR-AUC 0.8534 en validación cruzada y 0.8671 en test).
- [x] Semana 7 → importancia de variables en la rama `sprint3-importancia-variables`, con los 5 folds de train y sin test: palabras 0.1274, contexto 0.1106 y bigramas 0.0331 de caída de la PR-AUC al permutar cada bloque.
- [x] Semana 7 → variante D3 en la rama `sprint3-etiqueta-d3`, con las negativas que libera la equivalencia validada. D3 cumple la regla en la evaluación ampliada (+0.0022 en 5 de 5 *folds*) y queda por debajo en la común (-0.0012). D2 marca como evento al 42.6 % de las liberadas, frente al 18.7 % de las negativas CIE-10 de la evaluación común. Se decidió mantener D2 como referencia, también para HE2 y HE3.
- [x] Semana 8 → Sprint 3, búsqueda con *pruning* (MedianPruner por *fold*, 30 ensayos por método) en la rama `sprint3-hiperparametros-pruning`. La regla adopta la candidata (C 1.87 · A 60 000/3 · B 40 000/5 · sin pesos · sublinear_tf sí) y en *test* obtiene una PR-AUC de 0.8670 frente a 0.8671 de la actual. Se decidió evaluar la HE1 con la actual, que es la del lote de la revisión ciega y la de la matriz v4, y con la candidata como análisis de sensibilidad. Se evaluaron 102 de 150 *folds*, con registro en `logs/hpo_runs.csv`, *top-k*, importancia (PED-ANOVA), curva de aprendizaje y modelos con SHA-256 fuera de git.
- [x] Semana 11 → Sprint 4, otro algoritmo (NB-LR) y otra arquitectura (fusión tardía con *HistGradientBoosting*) en la rama `sprint4-semana11-mejora-modelo`, con los 5 folds y sin test: ninguno cumple la regla, ni frente a la configuración actual (diferencia media de PR-AUC -0.0490 y -0.0009) ni frente a la ganadora de la semana 8 (-0.0504 y -0.0023), y no cambia ninguna configuración.
- [x] Semana 12 → Sprint 5 (último *sprint*), análisis por subgrupos en la rama `sprint5-semana12-subgrupos`, con los 5 *folds* y sin *test*. La ROC-AUC es menor en la época CIE-9 (0.8400 frente a 0.9003) y en la familia Medicación (0.8173 frente a 0.8761 o más). La mejora E3 no cumple la regla (-0.0013) y no cambia ninguna configuración.
- [x] Semana 13 → avance del *sprint* en la rama `sprint5-semana13-slices`, con los 5 *folds* y sin *test*. Son problemáticos 9 de 42 *slices*, y se eligen OMED, Medicación, CIE-9, CSURG y Sistema/Organización. Ningún E4 cumple la regla, tampoco el añadido para el paso por UCI, y no cambia ninguna configuración.
- [x] Semana 13 → experimento obligatorio del catálogo, ablación por grupos de atributos, en la rama `sprint5-semana13-ablacion`, con los 5 *folds* y sin *test*. Aportan según la regla las palabras (-0.0211 de PR-AUC al retirarlas), el contexto (-0.0067) y los bigramas (-0.0030), y no cambia ninguna configuración.
- [ ] Sprint 3 → Evaluación por servicio, grupo de edad y decil de largo frente al modelo de contexto, recalibración a la prevalencia de 27.6 % y explicación de logística frente a LinearSVC. Avance: la HE1 comparó en el *test* A+B+C con el modelo de contexto por servicio, grupo de edad y decil de largo (rama `he1-contraste`, 26-11-2026). Las semanas 12 y 13 midieron la referencia en esos subgrupos con validación cruzada. La rama `sprint5-logistica-vs-linearsvc` comparó la logística con LinearSVC con los mismos atributos. Falta la recalibración.

---

## 📜 Licencia
Uso académico – Universidad Nacional de Ingeniería (UNI). Los datos de MIMIC-IV se rigen por el acuerdo de uso (DUA) de PhysioNet y no forman parte de este repositorio.
