# Mediciones de latencia del detector

Scripts del informe de latencia de la semana 15 (`entregables/semana15/Informe_latencia_CarlosPerez.md`). Miden el prototipo
de la carpeta `prototipo/` con el modelo de demostración y con historias clínicas inventadas. No usan ningún texto de MIMIC-IV.

## Requisitos

Los del prototipo (`prototipo/requirements.txt`), más `fastapi`, `uvicorn`, `aiohttp`, `psutil` y `matplotlib` para el servicio
mínimo, la prueba de carga y las figuras. La medición del 14-12-2026 en la computadora usó Python 3.13.9 (Anaconda), FastAPI 0.141.1,
uvicorn 0.52.1, aiohttp 3.13.2 y psutil 7.0.0. La del servidor usó Python 3.13.18 en Linux, con las mismas versiones de esos
paquetes (`latencia/servidor/Dockerfile`).

## Orden de ejecución

Desde la raíz del repositorio:

```
python -m latencia.medir_etapas        # tiempo por etapa, una historia a la vez (500 por juego)
python -m latencia.medir_arranque      # arranque en frío y memoria (10 procesos nuevos)
python -m latencia.medir_lotes         # micro-lotes de 1 a 128 historias
python -m latencia.optimizaciones      # texto compartido, assume_finite y micro-lotes, con comprobación de igualdad
python -m latencia.comparar_baseline   # línea de base A frente a A+B+C, tiempo de predicción
python -m latencia.perfil_bloque_c     # perfil del bloque C (18 variables y largo de la nota)
python -m latencia.carga --workers 1 4 --robustez --salida carga_rep1.json   # carga y entradas inválidas
python -m latencia.carga --workers 1 4 --salida carga_rep2.json
python -m latencia.carga --workers 1 4 --salida carga_rep3.json
python -m latencia.resumen_carga       # mediana y rango de las tres repeticiones
python -m latencia.graficos            # figuras
python -m latencia.medir_prototipo     # después del informe: el texto compartido ya llevado al prototipo
```

El primer script entrena los dos modelos de demostración en `latencia/_modelos/` (fuera de git), con el mismo comando que usa el
contenedor (`python -m prototipo.modelo_demo`). El campo `commit` de los resultados identifica el sistema medido; los scripts de
esta carpeta se guardan en la rama `sprint5-semana15-latencia`. `comun.py` se ajustó después de medir etapas, lotes y arranque, y
genera los mismos juegos de textos (mismo largo por percentil). Cada script deja un JSON en `latencia/resultados/` con el entorno (CPU, memoria,
versiones, commit), las huellas SHA-256 de los modelos y los percentiles.

En la rama `sprint5-prototipo-mejoras-latencia`, el detector del prototipo ya usa el texto compartido y el contrato rechaza los
textos de más de 100 000 caracteres. Por ello, en esa rama los scripts que llaman a `detector.detectar()` (etapas, lotes,
arranque, `assume_finite`, servicio mínimo y carga) ya no reproducen el sistema medido en el informe, y el caso límite de
1 000 000 de caracteres responde 422. Para reproducir el informe se usa la rama `sprint5-semana15-latencia`.

Durante la prueba de carga conviene que la máquina no tenga otra carga. El cliente y el servicio corren en la misma máquina. En la
medición del 14-12-2026 la máquina siguió en uso para tareas ligeras durante las tres repeticiones, y así lo declara el informe. Los archivos `carga_preliminar_1.json` y `carga_preliminar_2.json` son dos corridas anteriores a la versión final de `carga.py` (sin calentamiento ni latencia censurada); la primera se hizo con la máquina en uso para otras tareas.

## Medición en el servidor (14-12-2026)

Es el paso 6 de los próximos pasos del informe. Se midió en el servidor de demostración (vigia.metacalidad.cloud), con el
prototipo de esta rama ya desplegado. El servidor es un VPS con 2 núcleos virtuales AMD EPYC 9354P, 7.8 GiB de memoria y Linux, y
lo comparten otras aplicaciones.

Las pruebas corrieron en un contenedor aparte, armado sobre la imagen publicada del prototipo. Esa imagen se completó con las
dependencias del servicio mínimo y del cliente de carga (`latencia/servidor/Dockerfile`). El contenedor tuvo un límite de 1.5
núcleos y 1 GiB, para dejar CPU a las demás aplicaciones. El prototipo publicado siguió en línea y sin cambios. Se midió el
*commit* `cf0d902`, entre las 13:57 y las 14:12, hora de Lima. Los JSON del servidor registran la hora en UTC (18:57 a 19:12), y
los de la computadora, en hora de Lima. Al terminar se borraron el contenedor, su imagen y la copia del repositorio.

Los pasos fueron estos. Se clonó la rama en una carpeta temporal del servidor y se copiaron a `latencia/_modelos/` los dos modelos
publicados, tomados del volumen `/datos` del contenedor del prototipo. Luego se ejecutó, desde la raíz de esa copia:

```
docker build -t mia14-latencia:prueba -f latencia/servidor/Dockerfile latencia/servidor
docker run -d --name mia14-latencia --cpus=1.5 --memory=1g -v "$PWD":/trabajo -w /trabajo mia14-latencia:prueba sh latencia/servidor/medir.sh
```

El guion `latencia/servidor/medir.sh` deja los resultados en `latencia/resultados/servidor/`. En esos JSON se omitió la versión
del núcleo de Linux del servidor.

La huella SHA-256 de los modelos publicados es distinta de la de los modelos de la computadora (47a89963… y f41570f7…, frente a
731eaea3… y 76992417…). Sin embargo, `latencia/servidor/comparar_modelos.py` muestra que los vocabularios, los IDF y los 1 963
atributos del modelo principal son iguales. La mayor diferencia entre sus coeficientes y términos independientes fue de 6.2 ×
10⁻¹¹. En el modelo del Id. de Evento, los vocabularios y los IDF también son iguales, y la mayor diferencia fue de 2.9 × 10⁻¹⁵.
Por ello, las diferencias de tiempo no vienen del modelo.

La medición difiere de la del informe en tres puntos. La prueba de carga usó un solo proceso y escalones de 5 a 25 peticiones por
segundo, porque el servidor tiene 2 núcleos compartidos. Además, las etapas, la carga y el arranque de la computadora se midieron
en la rama del informe (*commit* `ddd3692` con cambios sin guardar), sin el texto compartido. Solo `medir_prototipo` corrió el
mismo código en las dos máquinas. De las etapas se comparan las que no cambian entre las dos ramas. Por último, el servidor usó
Python 3.13.18 en Linux, y la computadora, Python 3.13.9 en Windows.

### Una historia a la vez

Tabla S1. Detector con el texto compartido, una historia a la vez (ms)

| Juego | Computadora p50 | Computadora p95 | Computadora p99 | Servidor p50 | Servidor p95 | Servidor p99 |
|---|---|---|---|---|---|---|
| Corto (mediana de 1 013 caracteres) | 11.2 | 15.5 | 22.6 | 22.6 | 111.4 | 288.7 |
| Largo (mediana de 10 230 caracteres) | 13.8 | 18.3 | 21.6 | 27.7 | 97.7 | 162.7 |

Fuente: `prototipo_texto_compartido.json` de cada máquina, 500 historias por juego. En la computadora se midió a las 13:27.

Como se aprecia en la Tabla S1, en el servidor la mediana fue el doble que en la computadora. El p95 fue de 5.3 a 7.2 veces el de
la computadora. El texto compartido redujo la mediana en 15.2 % con historias cortas y en 24.1 % con largas (en la computadora,
9.5 % y 24.2 %). Las 500 historias de cada juego dieron la misma salida por las dos vías, y las probabilidades sin redondear
fueron idénticas.

Tabla S2. Etapas de una historia larga (mediana de 9 877 caracteres), en ms

| Etapa | Computadora p50 | Servidor p50 | Cambio en la mediana | Servidor p95 |
|---|---|---|---|---|
| Variables del texto | 3.10 | 3.76 | +21 % | 10.05 |
| Tabla | 5.34 | 6.19 | +16 % | 19.32 |
| Bloque A, palabras | 3.10 | 3.31 | +7 % | 9.44 |
| Bloque B, bigramas | 3.61 | 3.74 | +4 % | 10.01 |
| Bloque C, dominio | 12.15 | 11.87 | −2 % | 30.09 |
| Id. de Evento (Anexo N.° 02) | 8.66 | 8.71 | +1 % | 22.38 |
| Códigos CIE | 1.68 | 1.68 | 0 % | 5.52 |
| Abrir la base | 2.08 | 0.94 | −55 % | 2.94 |
| Guardar en la base | 4.08 | 14.43 | +253 % | 36.63 |

Fuente: `etapas.json` de cada máquina, 500 historias. En la computadora se midió a las 9:37. Se omiten el contrato y el
clasificador, cuya mediana es menor de 0.3 ms.

En la Tabla S2 se observa que los bloques del modelo (A, B, C e Id. de Evento) tardaron en el servidor entre 2 % menos y 7 % más
que en la computadora. Con historias cortas, la diferencia fue de 10 % menos a 4 % más. Guardar en la base SQLite, en el disco del
servidor, fue la etapa más lenta: 3.5 veces la de la computadora con historias largas y 3.1 veces con cortas. El p95 de los
bloques del modelo fue de 1.5 a 2.2 veces el de la computadora.

Las dos comparaciones no dan la misma razón porque la referencia de la computadora cambió. En el servidor, el detector tardó casi
lo mismo en las etapas y en `medir_prototipo`: 28.8 y 27.7 ms en la mediana con historias largas. Las etapas suman además los
códigos CIE, de unos 1.7 ms. En la computadora, `detector.detectar()` con el *pipeline* original tardó 35.8 ms en las etapas
(9:37), 26.7 ms en `optimizaciones` (10:31, sin códigos CIE) y 18.2 ms en `medir_prototipo` (13:27, sin códigos CIE). Es decir, la computadora varió casi al doble entre la
mañana y la tarde, por una causa que no se determinó. Por ello, el servidor tardó entre lo mismo y el doble que la computadora,
según la corrida de la computadora que se tome como referencia.

### Carga con un proceso

Tabla S3. Prueba de carga con un proceso e historias largas (mediana de tres repeticiones y rango)

| Tasa ofrecida (por segundo) | p50 (ms) | p95 (ms) | Respuestas por segundo | Errores (%) | Repeticiones que cumplen el objetivo | p95 en la computadora (ms) |
|---|---|---|---|---|---|---|
| 5 | 49.3 (48.2 a 71.0) | 110.4 (102.6 a 2 604.0) | 5.0 | 0 | 2 de 3 | No medido |
| 10 | 53.9 (47.6 a 66.6) | 172.8 (130.1 a 1 916.7) | 10.0 | 0 | 1 de 3 | 44.4 |
| 15 | 65.4 (52.5 a 7 991.7) | 5 702.7 (788.7 a 9 482.6) | 12.1 (11.3 a 14.9) | 0 (0 a 0.33) | 0 de 3 | 40.5 |
| 20 | 2 038.0 (49.6 a 3 893.5) | 5 539.4 (428.8 a 7 817.1) | 16.4 (14.8 a 19.8) | 0 | 0 de 3 | 40.5 |
| 25 | 6 920.2 (4 193.4 a más de 10 000) | Más de 10 000 (9 933.7 a más de 10 000) | 14.1 (3.9 a 16.6) | 14.6 (1.8 a 76.0) | 0 de 3 | 38.9 |

Fuente: `carga_rep1.json` a `carga_rep3.json` y `carga_resumen.json` de `latencia/resultados/servidor/`. La última columna sale de
`carga_resumen.json` de la computadora, medida en la rama del informe. El objetivo de servicio es el del informe: p95 menor de
150 ms y errores por debajo de 0.5 %. “Más de 10 000” indica una latencia censurada por el tiempo límite de 10 s.

Como se aprecia en la Tabla S3, un proceso cumplió el objetivo de servicio a 5 peticiones por segundo en dos de tres
repeticiones, y a 10 por segundo en una de tres. Desde 15 por segundo no lo cumplió en ninguna. El mayor rendimiento fue de 19.8
respuestas por segundo, y a 25 por segundo agotaron su tiempo entre el 1.8 % y el 76.0 % de las peticiones. En la computadora, un
proceso cumplió el objetivo hasta 30 por segundo en la mediana y hasta 15 en las tres repeticiones.

Las repeticiones no se comportaron igual. En la primera, a 15 por segundo, la mediana fue de 7 991.7 ms. En la segunda, a 20 por
segundo, el p95 fue de 428.8 ms. Desde 15 por segundo, la CPU del servicio tuvo una mediana de 0.48 a 0.81 núcleos por escalón
mientras la cola crecía. Su máximo llegó a 1.0 núcleo a 20 y 25 por segundo. La memoria del servicio fue de 235 a 272 MiB
(máximo por escalón), dentro del límite de 1 GiB.

### Arranque

En diez procesos nuevos, importar el prototipo tardó 2.26 s en la mediana (p95 de 3.24 s) y abrir los modelos 0.80 s (p95 de
1.46 s). En la computadora, con la rama del informe, fueron 2.29 y 0.74 s. En esta rama, abrir los modelos incluye preparar y
comprobar el texto compartido. Después de abrir los modelos, el proceso ocupó 215 MiB, frente a 179 MiB en la computadora. La
primera detección tardó 31 ms en la mediana.

### Límites de la medición en el servidor

1) El servidor es compartido. Antes de la prueba, la carga media del sistema de 1, 5 y 15 minutos iba de 2.9 a 3.5, con 2
   núcleos. En una lectura de `top`, el hipervisor tomaba el 13.8 % de la CPU (*steal*). Tres minutos después de terminar, la
   carga media iba de 3.8 a 4.7, e incluía la de la propia prueba. Estas lecturas no se guardaron en archivos. Durante la prueba no
   se midió el *steal* ni el tiempo que la cuota del contenedor quitó a la CPU.
2) La referencia de la computadora varió casi al doble entre la mañana y la tarde. Por ello, la razón entre el servidor y la
   computadora va de lo mismo al doble, según la corrida que se compare.
3) El cliente y el servicio corrieron en el mismo contenedor y compartieron los 1.5 núcleos. La CPU del cliente tuvo una mediana
   de 0.00 a 0.04 núcleos por escalón. Sus máximos no son fiables, porque llegaron a 11.31 núcleos con una cuota de 1.5, y solo se
   usan las medianas.
4) Los escalones se corrieron siempre en orden creciente, y las tres repeticiones, una tras otra en unos 15 minutos. Por ello, la
   tasa ofrecida y el momento de la medición se confunden.
5) Se midió un contenedor con 1.5 núcleos, no el contenedor publicado. No se midieron Streamlit, la red ni HTTPS. Las peticiones
   llegaron a intervalos regulares, como en el informe.
6) Las etapas, `medir_prototipo` y el arranque se midieron una sola vez; la carga, tres veces.

### Qué indica

Con una historia a la vez, el detector tardó de 23 a 28 ms en la mediana del servidor, y la secuencia completa con la base, de
45 a 46 ms. Con un proceso, el servidor cumplió el objetivo de servicio solo a 5 y a 10 peticiones por segundo, y no en todas las
repeticiones. A esas dos tasas, el p95 pasó de 1.9 s en una de las tres.

Desde 15 por segundo, la cola creció hasta varios segundos mientras el servicio usaba menos de un núcleo en la mediana. Eso es
compatible con que el servicio no obtuviera la CPU que necesitaba en un servidor compartido, pero no lo prueba, porque no se midió
el *steal* durante la prueba. Si el detector se ofrece como servicio, se recomienda repetir la medición en un servidor con núcleos
propios, y registrar durante la prueba el *steal* y la limitación de la cuota (`cpu.stat` del contenedor).

## Archivos

| Archivo | Qué hace |
|---|---|
| `comun.py` | Variables de entorno del contenedor, entrenamiento de los modelos, juegos de textos corto y largo, percentiles (también censurados), entorno medido (en Linux, el procesador y los límites del contenedor) y carpeta de resultados, que la variable `LATENCIA_RESULTADOS` puede cambiar por otra relativa a la raíz |
| `medir_etapas.py` | Tiempo de cada etapa de la pantalla “Detectar” y de la secuencia completa |
| `medir_arranque.py` | Importar el prototipo, abrir los modelos, memoria y primeras detecciones en procesos nuevos |
| `medir_lotes.py` | Tiempo por lote y por historia con lotes de 1, 8, 16, 32, 64 y 128 |
| `optimizaciones.py` | Texto compartido entre los cuatro vectorizadores (tres brazos en orden rotado), `assume_finite` con control y igualdad de los micro-lotes |
| `comparar_baseline.py` | Tiempo de predicción de la línea de base A frente a A+B+C |
| `perfil_bloque_c.py` | Perfil con cProfile del bloque C |
| `servicio_minimo.py` | Servicio HTTP (FastAPI) con la misma secuencia, solo para la prueba de carga; no se despliega |
| `carga.py` | Cliente asíncrono con llegada a tasa fija, escalones de 10 a 100 peticiones por segundo, entradas inválidas y casos límite |
| `resumen_carga.py` | Mediana y rango de las repeticiones de la prueba de carga |
| `graficos.py` | Figuras del informe |
| `medir_prototipo.py` | Después del informe, en la rama `sprint5-prototipo-mejoras-latencia`: `detector.detectar()` con el texto compartido ya llevado al prototipo y sin él, en orden alternado, con comprobación de que la salida es la misma |
| `servidor/Dockerfile` | Imagen solo para medir en el servidor: la del prototipo publicado, más las dependencias del servicio mínimo y del cliente de carga (FastAPI, uvicorn, aiohttp y psutil) y git; el código viene de la copia montada; no se despliega |
| `servidor/medir.sh` | Guion de la medición en el servidor: etapas, `medir_prototipo`, arranque, tres repeticiones de carga con un proceso y su resumen |
| `servidor/comparar_modelos.py` | Compara dos copias de los modelos de demostración: huellas, vocabularios, IDF, atributos y coeficientes |
| `resultados/servidor/` | Resultados de la medición en el servidor (14-12-2026) |
