# Informe de latencia del detector de eventos adversos

Tesis: Detección Automatizada y Priorización de Eventos Adversos en Notas Clínicas mediante un Flujo de Procesamiento (Pipeline) de NLP y Aprendizaje Automático — Aplicación de la Matriz de Priorización del Modelo GEMSES sobre MIMIC-IV

Autor: Carlos Pérez Pérez · Curso: MIA-14 Trabajo de Investigación II · Docente: Glen Rodríguez · Rama `sprint5-semana15-latencia` · diciembre de 2026

## 1. Objetivo

La clase del 11 de diciembre, “Prueba con *stakeholder* y latencia”, pide para esta semana tres productos. El primero es el
comparativo de la línea de base frente al modelo actual, en lo técnico y en la percepción del usuario. El segundo es un informe de
latencia con p50, p95, *throughput* y errores, junto con las optimizaciones probadas. El tercero es la evidencia: scripts,
registros, tablas y figuras.

El protocolo de perfilado de la misma clase pide medir la latencia por etapa y probar ONNX, `torch.compile` o TensorRT. También
pide micro-lotes de 8 a 16 y una prueba de carga en escalones de 10 a 100 peticiones por segundo. La entrega es una tabla de p50 y
p95 por plataforma, con el consumo.

Como indicador se usa el objetivo de servicio que la presentación da de ejemplo: p95 menor de 150 ms y errores por debajo de
0.5 %. Aún no hay un objetivo acordado con el usuario. Este informe cubre la parte técnica, y la percepción del usuario queda como
paso siguiente (sección 7).

## 2. Cómo se midió

Se midió en local el detector del servidor de demostración, de la rama `sprint5-semana14-servidor` (*commit* `ddd3692`). El
modelo es la configuración A+B+C con regresión logística: palabras (A), bigramas (B) y un bloque C con 18 variables del contexto y
el largo de la nota. Se entrenó con las 600 historias clínicas inventadas del modelo de demostración, igual que al arrancar el
contenedor. Junto a él se abre el modelo que propone el Id. de Evento del Anexo N.° 02.

No se usó ningún texto de MIMIC-IV. Las historias de prueba se armaron con las plantillas de la demostración. Las largas tienen el
largo de las epicrisis del corpus: una mediana de 9 877 caracteres en la prueba por etapas, frente a 9 932 en el corpus.

Se hicieron ocho pruebas: tiempo por etapa, perfil del bloque C, arranque, micro-lotes, carga, entradas inválidas, optimizaciones y
línea de base (Anexo A.1). En las dos últimas, cada variante se midió con las mismas historias y en orden alternado o rotado. Los
micro-lotes y la carga con uno y con cuatro procesos se midieron en secuencia.

Las cifras de pruebas distintas no se comparan entre sí. Por ejemplo, la detección de una historia larga tuvo una mediana de
26.7 ms en la prueba de optimizaciones y de 35.8 ms en la prueba por etapas. Las dos se hicieron con menos de una hora de
diferencia.

La prueba de carga necesita pedir detecciones por HTTP, y la aplicación Streamlit no ofrece esa interfaz. Por ello se armó un
servicio mínimo con FastAPI que ejecuta la misma secuencia, sin guardar en la base. Ese servicio no se despliega. Un cliente propio
envía cada petición a su hora, sin esperar a las anteriores, desde la misma computadora.

La latencia de carga se cuenta desde la hora programada hasta el fin de la respuesta, y así incluye la espera en cola. Una petición
sin respuesta correcta cuenta como mayor que el tiempo límite de 10 s. Antes de cada prueba se envían 5 s de peticiones que no se
cuentan. La prueba se repitió tres veces, y se informa la mediana con el rango.

El principal límite es que se midió el modelo de demostración en Windows, y no el de MIMIC-IV en el servidor. El Anexo A.9 reúne
los demás.

## 3. Resultados de latencia

### 3.1 Resumen por plataforma

La Tabla 1 resume lo medido en el formato que pide la presentación. Solo la CPU tuvo medición. ONNX y la GPU se descartaron por
las razones de la sección 4.

Tabla 1. Latencia y consumo por plataforma

| Plataforma | p50 a 10 peticiones por segundo (ms) | p95 a 10 por segundo (ms) | p99 a 10 por segundo (ms) | Mayor tasa probada que cumple el objetivo de servicio | CPU a esa tasa (núcleos) | Rendimiento máximo (respuestas por segundo) | Memoria del servicio, mediana por escalón y pico (MiB) |
|---|---|---|---|---|---|---|---|
| CPU, 1 proceso | 30.8 | 44.4 | 51.4 | 30 en la mediana; 15 en las tres repeticiones | 0.86 | 30.0 | 201 a 218; pico 220 |
| CPU, 4 procesos | 29.9 | 42.3 | 54.5 | 75 en la mediana y en las tres repeticiones | 2.56 | 97.8 | 827 a 842; pico 855 |
| ONNX | No medido | No medido | No medido | | | | |
| GPU | No aplica | No aplica | No aplica | | | | |

Fuente: elaboración propia a partir de tres repeticiones de la prueba de carga (mediana; detalle en el Anexo A.4). El objetivo de
servicio es el ejemplo de la presentación, p95 menor de 150 ms y errores por debajo de 0.5 %. La memoria es la de todos los
procesos del servicio mínimo, sin Streamlit.

### 3.2 Carga

En la Figura 1 se observa la latencia y el rendimiento según la carga ofrecida, con historias largas de una mediana de 10 045
caracteres. Con un proceso, en la mediana de las tres repeticiones, el p95 se mantuvo por debajo de 70 ms hasta 30 peticiones por
segundo. En la primera repetición, sin embargo, el p95 pasó de 370 ms a 20 y 25 por segundo, y llegó a 2.7 s a 30.

Desde 50 peticiones por segundo, un proceso atendió de 23 a 27 por segundo y falló entre el 30 % y el 69 % de las enviadas, según
la repetición. Con cuatro procesos, el p95 se mantuvo por debajo de 60 ms hasta 50 por segundo en las tres repeticiones, y su
mediana fue de 81 ms a 75 por segundo. A 100 por segundo, cuatro procesos atendieron 97.8 en la mediana, sin errores y con un p95
de 816 ms.

En dos corridas preliminares, cuatro procesos no cumplieron el objetivo de servicio a 75 peticiones por segundo (Anexo A.7). Por
ello, estas cifras indican un orden de magnitud para esta computadora y no un límite exacto.

Figura 1. Latencia y rendimiento según la carga ofrecida

![Latencia y rendimiento según la carga ofrecida](../../latencia/resultados/fig_carga.png)

Fuente: elaboración propia a partir de tres repeticiones (mediana y rango).

### 3.3 Una historia a la vez

La Tabla 2 reparte el tiempo de una historia larga según el presupuesto de latencia de la presentación. Mide el cómputo dentro del
proceso, sin la red, la página de Streamlit ni HTTPS.

Tabla 2. Presupuesto de latencia de una historia larga (mediana)

| Parte | Etapas | ms | % |
|---|---|---|---|
| Red | No medida | | |
| Preprocesamiento | Variables del texto, contrato y tabla de entrada | 8.5 | 19 |
| Inferencia | Bloques A, B y C, regresión logística e Id. de Evento | 27.7 | 63 |
| Postproceso | Códigos CIE, abrir la base y guardar | 7.8 | 18 |
| Suma de las medianas | | 44.0 | 100 |

Fuente: elaboración propia a partir de 500 historias largas (Anexo A.2, Figura A1).

Como se aprecia en la Tabla 2, la inferencia ocupa el 63 % de la suma de las medianas. Dentro de ella, la regresión logística del
detector tarda 0.2 ms. La etapa más lenta es el bloque C, con 12.2 ms en la historia larga y 11.9 ms en la corta. Junto con la
tabla de entrada (5.3 ms), llega a 17.5 ms, el 40 % de la suma de las medianas en esta prueba.

## 4. Optimizaciones probadas

La Tabla 3 reúne las optimizaciones. La igualdad del resultado se comprobó en el texto compartido y en los micro-lotes.

Tabla 3. Optimizaciones probadas

| Optimización | Resultado | Estado |
|---|---|---|
| Micro-lotes de 8 a 16 historias | De 38.3 a 19.0 y 15.8 ms por historia (−50 % y −59 %). Con 128 historias juntas, las probabilidades y el Id. de Evento fueron idénticos a los de una por una | La carga por CSV ya procesa el archivo de una vez. La pantalla de una historia no agrupa |
| Texto compartido entre los cuatro vectorizadores | Inferencia de 23.2 a 16.5 ms en las historias largas (−29 %) y de 12.7 a 11.3 ms en las cortas (−11 %), con resultados idénticos | Probada fuera del prototipo. Falta llevarla al código con su prueba |
| Omitir la revisión de valores infinitos (`assume_finite`) | Detección de 26.7 a 25.5 ms en las historias largas (−4 %). La misma llamada repetida sin el cambio dio 26.7 ms | No se adopta, porque omite una validación de la entrada |
| Varios procesos | Cuatro procesos cumplieron el objetivo de servicio hasta 75 peticiones por segundo, frente a 30 de un proceso. La memoria pasó de un pico de 220 a uno de 855 MiB | El servidor corre un solo proceso de Streamlit, con un límite de 1 GiB de memoria |
| Precarga del modelo | Abrir los dos modelos tardó 0.74 s la primera vez en un proceso nuevo. La precarga evita repetirlo en cada interacción | Ya está en el prototipo |
| ONNX | No se intentó. Según el código del convertidor, el modelo no se exporta sin cambios | Requiere cambiar el modelo |
| GPU, `torch.compile` y TensorRT | No se probaron. Los componentes del modelo no corren en GPU con scikit-learn 1.7.2, y el modelo no usa PyTorch | No aplican a este modelo |

Fuente: elaboración propia (Anexo A). Los tiempos de cada fila salen de su propia prueba.

El mayor efecto vino de agrupar historias y de compartir el texto entre los vectorizadores, en ambos casos con resultados
idénticos. El Anexo A.8 detalla esa variante y las razones por las que no se probaron ONNX, la GPU, `torch.compile` ni TensorRT.

## 5. Comparativo de la línea de base frente al modelo actual

La presentación define la línea de base como el mejor modelo estable al cierre del Sprint 3. En esta tesis ese modelo ya es A+B+C,
y los sprints 4 y 5 no lo reemplazaron ([semana 11](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint4-semana11-mejora-modelo)
y [comparación con LinearSVC](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-logistica-vs-linearsvc)).
Por ello, el modelo actual se compara con las dos referencias que el proyecto fijó antes. La primera es A, solo con palabras, la
línea de base desde la semana 5. La segunda es C, el modelo de contexto sin texto, que es el comparador de la HE1.

Tabla 4. Línea de base (A) frente al modelo actual (A+B+C)

| Medida | A | A+B+C | Fuente |
|---|---|---|---|
| PR-AUC en la validación cruzada de MIMIC-IV, media ± desviación estándar de 5 *folds* | 0.8667 ± 0.0035 | 0.8732 ± 0.0025 | Semana 5 |
| Diferencia de PR-AUC con A, media ± desviación estándar | | 0.0065 ± 0.0017, mayor en 5 de 5 *folds* | Semana 5 |
| ROC-AUC en la misma validación | 0.8506 ± 0.0017 | 0.8562 ± 0.0021 | Semana 5 |
| Atributos con MIMIC-IV, media de los *folds* | 20 000 | 40 092 | Semana 5 |
| Predicción de un *fold* de validación con MIMIC-IV (s), media ± desviación estándar | 40.6 ± 18.3 | 31.7 ± 2.3 | Semana 5 |
| Atributos del modelo de demostración | 539 | 1 963 | Esta medición |
| Predicción de una historia larga con el modelo de demostración, p50 y p95 (ms) | 2.3 y 3.9 | 12.0 y 17.6 | Esta medición |

Fuente: elaboración propia. Semana 5: [`reportes/fe_resultados.json`](../../reportes/fe_resultados.json) y
[`reportes/fe_folds.csv`](../../reportes/fe_folds.csv), validación cruzada por paciente; cada *fold* de validación tiene cerca de un quinto de las 55 915 epicrisis de entrenamiento. Esta medición: 500 historias
largas inventadas, con las dos configuraciones entrenadas con las mismas 600 historias y medidas en orden alternado.

Como se aprecia en la Tabla 4, A+B+C ganó 0.0065 de PR-AUC en la validación cruzada y fue mejor en los 5 *folds*. Con el modelo de
demostración, una historia tardó unos 10 ms más en predecirse, que corresponden a los bloques B y C que A no tiene. Con MIMIC-IV y
en lote, en cambio, A+B+C no tardó más que A, aunque el tiempo de A varió mucho entre *folds*.

Frente a C, A+B+C ganó 0.0853 de ROC-AUC en la partición de prueba (0.8706 frente a 0.7853), con un IC 95 % por paciente de 0.0785
a 0.0923 ([registro de la HE1](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/he1-contraste)).
La robustez ante entradas inválidas se midió solo en el modelo actual (Anexo A.6). La percepción del usuario aún no se mide.

## 6. Hallazgos

Funciona la respuesta a una historia sola. Una historia del largo de una epicrisis real se procesó en 45.5 ms en la mediana y en
71.8 ms en el p95, sin la red ni la página. Con cuatro procesos, el servicio mínimo cumplió el objetivo de servicio hasta 75
peticiones por segundo en las tres repeticiones finales. Las entradas inválidas se rechazaron en menos de 3 ms, sin errores del
servidor.

No funciona bien la sobrecarga de un proceso. Pasado su límite, las peticiones de más terminaron en tiempo agotado o en fallo al
conectar, en vez de un rechazo inmediato, y el rendimiento bajó de 30 a unos 25 por segundo. Como el cliente y el servicio
comparten la computadora, esos fallos no se pueden atribuir solo al servicio. Tampoco hay un largo máximo en el contrato de
entrada, y una historia de 1 000 000 de caracteres tardó más de un segundo en responder.

En cuanto a la causa, en la prueba por etapas el bloque C y la tabla de entrada sumaron el 40 % del tiempo de una historia. Ese
costo casi no depende del largo del texto, y se reparte cuando se procesa por lotes. Las cuatro vectorizaciones repiten el mismo
trabajo sobre el texto, y la variante del texto compartido lo hace una sola vez. Un proceso no pasó de 1.2 núcleos ocupados, aunque
la computadora tiene 12 hilos, y cuatro procesos atendieron 3.3 veces lo que atendió uno.

Cuatro procesos ocuparon hasta 855 MiB, sin contar Streamlit, y el contenedor del servidor tiene un límite de 1 GiB. Por ello,
antes de usar varios procesos en el servidor se debe medir la memoria del servicio completo.

## 7. Próximos pasos

1) Acordar con el usuario el objetivo de servicio, con esta medición como línea de base.
2) Si el detector se ofrece como servicio, limitar la cola. Cuando el proceso ya tenga todo el trabajo que puede atender, la
   petición nueva se rechaza de inmediato, en vez de esperar hasta agotar su tiempo.
3) Fijar en el contrato un largo máximo, calculado sobre las epicrisis a las que se aplicará el detector. En el corpus, la más larga
   tiene 58 156 caracteres. El cuadro de texto del servidor admite 20 000, y el 5 % de las historias largas de la prueba por etapas
   pasó de 20 228.
4) Llevar el texto compartido al prototipo, con una prueba que compare sus probabilidades con las del *pipeline* original.
5) Medir el modelo entrenado con MIMIC-IV en la computadora con acceso a esos datos.
6) Repetir la medición en el servidor de demostración, con su procesador, su memoria y su límite de 1 GiB.
7) Hacer la prueba con usuarios que pide la presentación, para completar el comparativo con la percepción del usuario.

## Anexo A. Detalle de las pruebas

### A.1 Entorno y pruebas realizadas

La computadora fue una portátil con Intel Core i5-11400H (6 núcleos y 12 hilos), 15.6 GiB de memoria y Windows 11, conectada a
la corriente. Se usó Python 3.13.9 de la distribución Anaconda, con scikit-learn 1.7.2, NumPy 2.3.5 y pandas 2.3.3. Esas tres son
las versiones que fija el archivo de requisitos del prototipo, cuyo contenedor usa la imagen `python:3.13-slim`. El servicio mínimo
y el cliente usaron FastAPI 0.141.1, uvicorn 0.52.1, aiohttp 3.13.2 y psutil 7.0.0.

Las historias largas se alargaron hasta un largo sorteado de una distribución log-normal. Esa distribución se ajustó a la mediana y
al rango intercuartílico del largo de las 70 000 epicrisis del corpus. El juego largo de la prueba por etapas quedó con una mediana
de 9 877 caracteres y 1 486 palabras. El corpus tiene una mediana de 9 932 caracteres y 1 515 palabras.

El campo de *commit* de los resultados (`ddd3692-dirty`) identifica el sistema medido. La copia de trabajo solo agregó una carpeta a
la lista de archivos que git ignora. Los scripts de medición se guardan en esta rama. El que arma los juegos de textos se ajustó
después de las pruebas por etapa, de micro-lotes y de arranque, y se comprobó que genera juegos con el mismo largo.

Tabla A1. Pruebas realizadas

| Prueba | Qué mide | Tamaño |
|---|---|---|
| Por etapa | Tiempo de cada etapa y de la secuencia completa, una historia a la vez | 500 historias por juego, más 30 de calentamiento que no se cuentan |
| Perfil del bloque C | Funciones que ocupan el tiempo del bloque C, con cProfile | 200 llamadas de una historia |
| Arranque | Tiempo de importar los módulos del detector y de abrir los modelos, memoria y primeras detecciones | 10 procesos nuevos |
| Micro-lotes | Tiempo por lote y por historia, con lotes de 1 a 128 historias largas | 30 lotes por tamaño, más 3 de calentamiento |
| Carga | Latencia, rendimiento, errores, CPU y memoria con llegada a tasa fija | 8 escalones de 10 a 100 peticiones por segundo, de 20 s cada uno, con 1 y con 4 procesos, en tres repeticiones |
| Entradas inválidas y casos límite | Respuesta a textos cortos, JSON cortado y textos de 100 000 y 1 000 000 de caracteres | 400 peticiones a 20 por segundo y 3 por caso límite |
| Optimizaciones | Tiempo con y sin cada cambio, y diferencia en el resultado | 500 historias por juego, más 30 de calentamiento |
| Línea de base | Tiempo de predicción de A y de A+B+C | 500 historias por juego, más 30 de calentamiento |

Fuente: elaboración propia.

### A.2 Tiempo por etapa

Como se aprecia en la Tabla A2, la secuencia completa tardó 45.5 ms en la mediana con las historias largas y 34.7 ms con las
cortas. Incluye las variables del texto, el modelo, el Id. de Evento, los códigos CIE y el guardado en la base.

Tabla A2. Tiempo de una historia, de punta a punta dentro del proceso (ms)

| Juego | p50 | p95 | p99 | Máximo |
|---|---|---|---|---|
| Cortas (mediana de 1 000 caracteres) | 34.7 | 47.3 | 58.2 | 68.2 |
| Largas (mediana de 9 877 caracteres) | 45.5 | 71.8 | 82.8 | 93.3 |

Fuente: elaboración propia a partir de 500 historias por juego.

En la Figura A1 se observa el tiempo de cada etapa. Las que leen el texto crecen con el largo. Las variables tomadas del texto, los
bloques A y B y el Id. de Evento suman 6.6 ms en la historia corta y 18.5 ms en la larga. La mayor es el Id. de Evento (8.7 ms),
que aplica al texto sus propios vectorizadores de palabras y bigramas. Abrir la base tarda 2.1 ms, y en cada conexión vuelve a
ejecutar la creación del esquema. Guardar tarda 4.1 ms.

Figura A1. Mediana del tiempo por etapa

![Mediana del tiempo por etapa](../../latencia/resultados/fig_etapas.png)

Fuente: elaboración propia a partir de 500 historias por juego.

En la prueba por etapas, el tiempo del bloque C incluye seleccionar sus columnas de la tabla. El perfil lo midió aparte, con las
columnas ya seleccionadas, y el bloque tardó 7.1 ms por llamada. Con cProfile, cerca del 40 % del tiempo fue la validación de la
entrada en los imputadores, y cerca del 20 % la selección de columnas de pandas. El perfilador alarga cada llamada, por lo que esos
porcentajes son aproximados.

### A.3 Arranque y memoria

Según la Tabla A3, un proceso nuevo tardó 2.3 s en importar los módulos del detector y 0.74 s en abrir los dos modelos. La apertura
incluye la verificación de su huella SHA-256. La aplicación abre los modelos una sola vez por proceso (`st.cache_resource`). En la
prueba por etapas, con scikit-learn ya importado, abrir los dos modelos tardó 52 ms en una sola medición. Ninguna de las dos
cifras incluye importar Streamlit.

Tabla A3. Arranque en frío y memoria (10 procesos nuevos)

| Medida | p50 | Máximo |
|---|---|---|
| Importar los módulos del detector (ms) | 2 292 | 2 367 |
| Abrir los dos modelos (ms) | 739 | 790 |
| Primera detección (ms) | 31.9 | 40.9 |
| Detecciones 6 a 26 (ms) | 28.6 | 50.4 |
| Memoria del proceso con los modelos abiertos (MiB) | 179 | 179 |

Fuente: elaboración propia. Las detecciones no incluyen el guardado en la base. Los diez procesos corrieron seguidos, con los
archivos ya en la memoria del sistema.

Abrir los modelos sumó 31 MiB a la memoria del proceso. La primera detección tardó 3.3 ms más que la mediana de las siguientes.

### A.4 Prueba de carga por escalón

La Tabla A4 da cada escalón de la prueba de carga con historias largas, con la mediana de las tres repeticiones y su rango.

Tabla A4. Prueba de carga del servicio mínimo (historias largas)

| Procesos | Peticiones ofrecidas por segundo | p50 (ms) | p95 (ms), mediana y rango | Atendidas por segundo | Errores (%) | CPU (núcleos) |
|---|---|---|---|---|---|---|
| 1 | 10 | 30.8 | 44.4 (38.9 a 44.5) | 10.0 | 0 | 0.28 |
| 1 | 15 | 30.0 | 40.5 (38.4 a 50.5) | 15.0 | 0 | 0.43 |
| 1 | 20 | 29.5 | 40.5 (39.3 a 375.3) | 20.0 | 0 | 0.55 |
| 1 | 25 | 29.2 | 38.9 (38.2 a 371.1) | 25.0 | 0 | 0.70 |
| 1 | 30 | 30.1 | 65.5 (59.2 a 2 653.2) | 30.0 | 0 | 0.86 |
| 1 | 50 | 2 296.7 | más de 10 000 | 25.7 | 31.2 (30.2 a 38.5) | 1.01 |
| 1 | 75 | más de 10 000 | más de 10 000 | 26.4 | 52.8 (51.5 a 54.2) | 1.01 |
| 1 | 100 | más de 10 000 | más de 10 000 | 24.1 | 66.9 (65.2 a 69.0) | 1.01 |
| 4 | 10 | 29.9 | 42.3 (39.6 a 48.1) | 10.0 | 0 | 0.28 |
| 4 | 15 | 30.1 | 44.8 (42.5 a 56.3) | 15.0 | 0 | 0.43 |
| 4 | 20 | 28.7 | 41.5 (38.7 a 47.8) | 20.0 | 0 | 0.55 |
| 4 | 25 | 29.0 | 38.7 (37.8 a 51.2) | 25.0 | 0 | 0.68 |
| 4 | 30 | 29.1 | 41.1 (38.7 a 47.5) | 30.0 | 0 | 0.83 |
| 4 | 50 | 29.2 | 40.3 (39.2 a 48.3) | 50.0 | 0 | 1.44 |
| 4 | 75 | 42.1 | 81.0 (79.2 a 132.7) | 74.8 | 0 | 2.56 |
| 4 | 100 | 237.9 | 815.9 (491.7 a 1 000.0) | 97.8 | 0 | 4.02 |

Fuente: elaboración propia a partir de tres repeticiones, con 20 s por escalón. Las peticiones sin respuesta correcta en 10 s
cuentan como de más de 10 s. Los errores son tiempos agotados y fallos al conectar. La CPU es la mediana de los núcleos ocupados
por el servicio.

Con un proceso, a 50 peticiones por segundo la mayoría de los errores fueron tiempos agotados (620 de 999 en las tres
repeticiones). A 75 y 100 por segundo, la mayoría fueron fallos al conectar (1 780 de 2 377 y 3 362 de 4 021). La memoria tuvo un
pico de 220 MiB con un proceso y de 855 MiB con cuatro.

### A.5 Micro-lotes

La Tabla A5 muestra que, con lotes de 128 historias, el costo por historia bajó de 38.3 ms a 11.2 ms. El rendimiento subió de 26 a
89 historias por segundo. Con los lotes de 8 a 16 que sugiere la presentación, el costo por historia bajó a la mitad o menos. A
cambio, el lote completo tarda más, y el p95 de un lote de 8 fue de 178 ms. La Figura A2 muestra las dos tendencias.

Tabla A5. Tiempo por historia y por lote (historias largas)

| Historias por lote | Por historia, p50 (ms) | Lote completo, p95 (ms) | Historias por segundo |
|---|---|---|---|
| 1 | 38.3 | 48 | 26 |
| 8 | 19.0 | 178 | 53 |
| 16 | 15.8 | 290 | 63 |
| 32 | 15.3 | 559 | 65 |
| 64 | 11.8 | 1 047 | 85 |
| 128 | 11.2 | 1 581 | 89 |

Fuente: elaboración propia a partir de 30 lotes por tamaño. Los tamaños se midieron en secuencia, con historias sorteadas en cada
lote. Incluye las variables tomadas del texto y la detección, sin el guardado.

Figura A2. Efecto del tamaño del lote

![Efecto del tamaño del lote](../../latencia/resultados/fig_lotes.png)

Fuente: elaboración propia.

### A.6 Entradas inválidas y casos límite

La Tabla A6 resume la prueba de entradas inválidas, hecha con un proceso. Los textos de menos de 100 caracteres y los JSON
cortados se rechazaron con el código 422 en menos de 3 ms (mediana). Ninguna petición produjo un error del servidor. Las historias
válidas mezcladas con ellas tuvieron un p95 de 40.1 ms.

Tabla A6. Respuesta a entradas inválidas y a casos límite de largo

| Entrada | Peticiones | Respuesta esperada | Respuestas como se esperaba | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|
| Historia larga válida | 332 | 200 | 332 | 28.4 | 40.1 |
| Texto de menos de 100 caracteres | 34 | 422 | 34 | 2.5 | 3.6 |
| JSON cortado | 34 | 422 | 34 | 1.8 | 2.8 |
| Texto de 100 000 caracteres | 3 | 200 | 3 | 101.0 | |
| Texto de 1 000 000 de caracteres | 3 | 200 | 3 | 1 098.5 | |

Fuente: elaboración propia, primera repetición de la prueba de carga. Las tres primeras filas se enviaron mezcladas, a 20
peticiones por segundo durante 20 s, y su tiempo se cuenta desde la hora programada. Los casos límite se enviaron de uno en uno, y
su tiempo se cuenta desde el envío. Se da la mediana de tres.

El contrato de entrada no fija un largo máximo, y por ello la historia de 1 000 000 de caracteres se aceptó. En el prototipo, la
pantalla “Detectar” del servidor limita el cuadro de texto a 20 000 caracteres. La lectura desde una base rechaza la consulta si
alguna historia pasa de 100 000. La carga por CSV admite archivos de hasta 50 MB en la configuración local, y el archivo de
despliegue del servidor fija ese tope en 2 MB. Esos topes de archivo acotan el total, pero no fijan un largo máximo por historia.

### A.7 Corridas preliminares de carga

Antes de la versión final de la prueba de carga se hicieron dos corridas preliminares, sin calentamiento y sin la latencia
censurada. Sus p95 se calcularon solo con las respuestas correctas. Sus resultados quedan como evidencia
([primera](../../latencia/resultados/carga_preliminar_1.json) y [segunda](../../latencia/resultados/carga_preliminar_2.json)).

La primera se hizo con la computadora en uso para otras tareas. En ella, un proceso se saturó desde 25 peticiones por segundo, y
cuatro procesos atendieron 74.8 por segundo a 75 ofrecidas, con un p95 de 261 ms. En la segunda, un proceso atendió 29.5 por
segundo a 30 ofrecidas, con un p95 de 434 ms. Cuatro procesos atendieron 64 por segundo a 75 ofrecidas, con un p95 de 4.2 s, y a 100 por segundo fallaron
el 6.3 % de las peticiones.

En las tres repeticiones finales, cuatro procesos atendieron 74.8 y 97.8 peticiones por segundo a 75 y 100 ofrecidas. La causa de
la diferencia con la segunda corrida preliminar no se determinó.

### A.8 Texto compartido, ONNX y GPU

El texto pasa por cuatro vectorizadores TF-IDF: palabras y bigramas del modelo de detección, y palabras y bigramas del modelo del
Id. de Evento. Cada uno vuelve a pasar el texto a minúsculas, quitar las tildes y separar las palabras. La variante hace ese
trabajo una sola vez y entrega a cada vectorizador sus términos ya armados.

Se probaron tres variantes en orden rotado: el *pipeline* original, los vectorizadores llamados uno por uno y el texto compartido.
En las historias largas, llamar a los vectorizadores sin los contenedores de scikit-learn bajó la inferencia de 23.2 a 21.5 ms
(−7 %). Compartir el texto la bajó de 21.5 a 16.5 ms (−23 %). En las 1 060 historias de la prueba, las matrices, las
probabilidades y el Id. de Evento fueron idénticos en las tres variantes.

No se intentó exportar a ONNX, porque el convertidor skl2onnx no está instalado. Se revisó su código en el repositorio
onnx/sklearn-onnx (*commit* `c18ed380fa`), en los convertidores de operadores. Al menos cinco partes del modelo no se convierten
tal como están:

1) Los cuatro vectorizadores quitan las tildes, y el convertidor solo acepta vectorizadores sin esa opción.
2) El bloque C aplica `np.log1p` con un `FunctionTransformer`, y el convertidor solo lo acepta sin función.
3) Las dos transformaciones propias del bloque C, el largo de la nota y la winsorización, no tienen convertidor.
4) El codificador de categorías agrupa las categorías poco frecuentes de `servicio` y `servicio_alta`. Según su código, el
   convertidor solo lo admite cuando recibe cada columna por separado, y aquí las recibe juntas, a la salida del imputador.
5) El imputador de las variables categóricas recibe texto y marca los faltantes con un valor numérico (NaN). El convertidor solo
   acepta un imputador de texto si el valor faltante también es texto.

Además, el convertidor cambia el patrón de palabras por defecto, que es el que usa este modelo, por otro que también acepta
palabras de una letra. Por eso los bigramas no serían idénticos aunque se resolvieran esos cinco puntos. Tampoco aparece en el código
del convertidor del imputador la opción que agrega columnas de marca de faltante (`add_indicator`), que usan los conteos y la edad.

No se usó la GPU de la computadora (GTX 1650). Según la documentación de scikit-learn 1.7.2, solo una lista corta de estimadores
corre en GPU, con los datos en arreglos de PyTorch o CuPy. La regresión logística, el vectorizador TF-IDF, los imputadores y el
codificador de categorías no están en esa lista. `torch.compile` optimiza código de PyTorch, y el modelo no usa PyTorch. TensorRT
tampoco se probó, porque no se obtuvo el modelo en ONNX y sus componentes no corren en GPU.

### A.9 Límites de la medición

1) Se midió en Windows con la distribución Anaconda. El servidor corre el contenedor `python:3.13-slim` en Linux. La memoria, el
   arranque y el reparto de conexiones entre procesos pueden cambiar.
2) El cliente de la prueba de carga corre en la misma computadora que el servicio. Durante las tres repeticiones, la computadora
   siguió en uso para tareas ligeras, como leer documentos y abrir un navegador. La CPU del cliente tuvo una mediana de 0.03 a
   0.12 núcleos por escalón, con picos de hasta 2.6 núcleos.
3) Las peticiones llegan a intervalos regulares. Con llegadas al azar, la cola crece más, por lo que estas cifras son optimistas.
4) Los textos son inventados y en español, y salen de las mismas plantillas con que se entrenó el modelo de demostración. Su
   vocabulario se parece más al del entrenamiento que el de un texto real. MIMIC-IV está en inglés.
5) El modelo de demostración tiene 539 términos en el bloque A y 1 383 en el B. Con MIMIC-IV, A+B+C tuvo una media de 40 092
   atributos en la semana 5, por lo que su tiempo y su memoria pueden ser mayores.
6) La medición no incluye la red, HTTPS, la contraseña ni el dibujo de la página de Streamlit. La latencia que percibe el usuario no
   se midió.
7) Tres repeticiones dan un rango, no un intervalo de confianza. El arranque se midió en 10 procesos, y su p95 es casi el máximo.
8) Los micro-lotes se midieron fuera de línea. En un servicio, la espera hasta llenar el lote se sumaría a su tiempo.

### A.10 Evidencia

La Tabla A7 reúne las fuentes del informe.

Tabla A7. Fuentes del informe

| Fuente | Qué aporta |
|---|---|
| [`latencia/`](../../latencia/) y su [README](../../latencia/README.md) | Scripts de cada prueba y orden de ejecución |
| [`latencia/resultados/`](../../latencia/resultados/) | Resultado de cada prueba con el entorno, el *commit*, las huellas SHA-256 de los modelos y los percentiles; registros de la prueba de carga, perfil del bloque C y figuras |
| [`reportes/eda_resumen.json`](../../reportes/eda_resumen.json) | Largo de las epicrisis del corpus |
| [`reportes/fe_resultados.json`](../../reportes/fe_resultados.json) | Calidad, atributos y tiempo de predicción de A y A+B+C en la validación cruzada de la semana 5 |
| [Rama `he1-contraste`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/he1-contraste), registro de métricas de la HE1 | Diferencia de ROC-AUC de A+B+C frente a C, con su IC 95 % por paciente |
| [`prototipo/`](../../prototipo/) | Sistema medido, con su contrato de entrada, su Dockerfile, su archivo de despliegue y su archivo de requisitos |
| Presentación “Prueba con *stakeholder* y latencia” (clase del 11 de diciembre) | Lo que se pide, el protocolo de perfilado, el presupuesto de latencia, el ejemplo de objetivo de servicio, la definición de la línea de base y la plantilla del reporte |
| Repositorio onnx/sklearn-onnx, *commit* `c18ed380fa`, convertidores de operadores, revisado el 14 de diciembre de 2026 | Límites de la exportación a ONNX |
| Documentación de scikit-learn 1.7.2, preguntas frecuentes (“Will you add GPU support?”) y soporte de Array API | Estimadores que corren en GPU |

Fuente: elaboración propia.
