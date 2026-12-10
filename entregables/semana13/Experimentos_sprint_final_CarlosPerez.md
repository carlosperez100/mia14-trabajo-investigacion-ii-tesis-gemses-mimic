# Experimentos del último *sprint*: ablación por grupos de atributos

Tesis: Detección Automatizada y Priorización de Eventos Adversos en Notas Clínicas mediante un Flujo de Procesamiento (Pipeline) de NLP y Aprendizaje Automático — Aplicación de la Matriz de Priorización del Modelo GEMSES sobre MIMIC-IV

Autor: Carlos Pérez Pérez · Curso: MIA-14 Trabajo de Investigación II · Docente: Glen Rodríguez · Rama `sprint5-semana13-ablacion` · diciembre de 2026

## 1. Lo que se pide

La asignación “Entregable semana 13” pide “ideas de posibles mejoras para este Sprint, además del análisis de errores y slicing (si el
tipo de data y el tema de tesis lo permite)”. Su documento adjunto, el “Catálogo de experimentos del último Sprint”, fija como obligatorio
“ejecutar un experimento relevante para los objetivos o hipótesis de la tesis, comparado con la mejor configuración estable del sprint
anterior”. También pide documentarlo en un archivo Markdown del repositorio, con resultados, tablas o gráficos y enlaces al código y a la
evidencia de ejecución. Este archivo cumple esa parte.

Para una tesis de aprendizaje automático con datos tabulares, el catálogo recomienda la “Ablación por grupos de variables” (sección 14).
La tesis combina el texto de la epicrisis con variables de contexto de la hospitalización. Las secciones del catálogo cubren datos tabulares,
*clustering*, visión, series temporales, datos sintéticos, imputación, refuerzo, sistemas de preguntas y modelos de lenguaje de gran tamaño (LLM), sistemas agénticos y
optimización. Ninguna trata la clasificación de texto. Por ello se eligió esa ablación, aplicada a los bloques de texto y a los grupos de variables del bloque de contexto. Responde a la pregunta de la
familia de ablación del catálogo: “¿Qué aporta un componente de la solución?”. Se relaciona con el objetivo específico 1 (OE1) de la tesis, que evalúa “el aporte
incremental del contenido textual de las epicrisis” frente a las variables de contexto (matriz de consistencia,
[`entregables/semana12`](../semana12/Matriz_consistencia_y_generalizacion_CarlosPerez.pdf)).

El documento tiene cuatro partes:

1) Experimento obligatorio: ablación por grupos de atributos (secciones 2 a 4).
2) Análisis de errores y *slicing* (sección 5).
3) Ideas de mejora (sección 6).
4) Dato para el plan de despliegue mínimo, que se entrega en la semana 14 (sección 7).

## 2. Punto de comparación

El punto de comparación es la configuración actual de la tesis. Entrena con la variante de datos D2, que deja fuera las epicrisis con
etiqueta dudosa, negativas o positivas. Sus atributos forman tres bloques: palabras sueltas (A), bigramas de palabras (B) y variables
de contexto de la hospitalización y el largo de la nota (C). A y B usan la ponderación TF-IDF sublineal (frecuencia del término por la
inversa de su frecuencia en los documentos), con 20 000 términos cada uno y frecuencia mínima 3. El clasificador es una regresión
logística con el hiperparámetro C en 1.0 y pesos balanceados.

Es la configuración del lote de la revisión ciega, la que usó la hipótesis específica 1 (HE1) y la referencia de las semanas 11, 12 y 13.
En validación cruzada tiene una PR-AUC (área bajo la curva de precisión y sensibilidad) de 0.8534. Su ROC-AUC (área bajo la curva
ROC, de característica operativa del receptor) es de 0.8582. Las dos se miden en 48 998 epicrisis sin etiqueta dudosa. Cada
epicrisis se evalúa en el *fold* en que fue de validación.

En la semana 8, la regla adoptó una candidata de la búsqueda de hiperparámetros, que la superaba por 0.0014 de PR-AUC en validación
cruzada. En el *test* quedaron prácticamente iguales (0.8670 frente a 0.8671), y la HE1 usa esa candidata solo como análisis de
sensibilidad. Desde la semana 11, ningún experimento de mejora superó a la configuración actual (sección 6, Tabla 4). Se toma la configuración actual
como la mejor configuración estable que pide el catálogo. Hay tres razones: la candidata no mantuvo su ventaja en el *test*, la HE1
y el lote usan la configuración actual, y ningún experimento posterior la superó.

## 3. Diseño, fijado antes de calcular

El diseño está en [`config/semana13_ablacion.yaml`](../../config/semana13_ablacion.yaml) y se guardó en la rama (*commit* f1ec803)
antes de calcular cualquier cifra de la ablación. El programa es [`src/ablacion_semana13.py`](../../src/ablacion_semana13.py).

Cada variante retira un solo componente de la referencia y se reentrena en los mismos 5 *folds*. Lo demás no cambia: las filas de
entrenamiento de D2, los hiperparámetros, la semilla 42 y las 48 998 epicrisis sin etiqueta dudosa que se evalúan. Así lo pide el catálogo para la ablación: “modificar o
retirar un componente, mantener comparables las demás condiciones y reentrenar si corresponde” (sección 15). Las variantes son nueve (Tabla 1).

Tabla 1. Variantes de la ablación

| Variante | Qué se retira | Atributos (media de 5 *folds*) |
|---|---|---|
| Referencia (A+B+C) | Nada | 40 091 |
| Sin A | palabras sueltas (TF-IDF, 20 000 términos) | 20 091 |
| Sin B | bigramas de palabras (TF-IDF, 20 000 términos) | 20 091 |
| Sin C | las 18 variables de contexto y el largo de la nota | 40 000 |
| Sin texto (solo C) | A y B juntos, es decir, todo el texto | 91 |
| C sin largo de la nota | largo de la epicrisis | 40 089 |
| C sin paciente | edad, horas en emergencia, sexo, tipo de ingreso, procedencia y seguro | 40 061 |
| C sin servicio | servicio al ingreso, servicio al alta, n.º de servicios distintos y paso por servicio quirúrgico | 40 053 |
| C sin hospitalización | estancia, n.º de traslados, n.º de unidades distintas, días en la unidad de cuidados intensivos (UCI), paso por UCI y destino al alta | 40 072 |
| C sin atención | n.º de medicamentos distintos prescritos y n.º de muestras para cultivo | 40 089 |

Fuente: elaboración propia a partir de [`config/semana13_ablacion.yaml`](../../config/semana13_ablacion.yaml),
[`src/variables_dominio.py`](../../src/variables_dominio.py) y [`reportes/semana13_ablacion_folds.csv`](../../reportes/semana13_ablacion_folds.csv).
Los atributos de la referencia son la suma de los de “Sin C” y “Sin texto” en cada *fold*.

Antes de medir, el programa verifica dos cosas en cada *fold*. La primera es que la referencia reentrenada reproduzca los puntajes de la
semana 12. La segunda es que el bloque C armado de nuevo coincida con el guardado en la caché. Las dos diferencias fueron 0 en los 5
*folds*. Así, entre la referencia y cada variante solo cambian las columnas retiradas.

La lectura usa la regla de las semanas 7, 8 y 12, en las dos direcciones:

- Aporta: al retirar el componente, la PR-AUC baja en al menos 4 de los 5 *folds*, y la caída media supera una desviación estándar de las
  diferencias por *fold*.
- Retirarlo mejora: la variante cumple la misma regla a su favor. No se adopta, por la Enmienda 7 (sección 2.5), y su *test* no se mide.
- Sin diferencia según la regla: ninguna de las dos.

La regla mide si la caída se repite entre *folds*, no si es grande. Por ello, junto a cada lectura se da la magnitud de la diferencia.

El intervalo de confianza del 95 % (IC 95 %) de cada diferencia sale de 200 remuestreos de pacientes, con la semilla 42 y los mismos remuestreos para todas las variantes.
Es un análisis no prerregistrado de la tesis, que se informa aparte (Enmienda 7, sección 2.5). No usa el *test*, no lee la revisión ciega
y no cambia el modelo de la HE1 ni el del lote.

## 4. Resultados

Tabla 2. Ablación por grupos de atributos: diferencia con la referencia (5 *folds*, 48 998 epicrisis sin etiqueta dudosa)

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

Fuente: elaboración propia a partir de [`reportes/semana13_ablacion.csv`](../../reportes/semana13_ablacion.csv) y [`reportes/semana13_ablacion_folds.csv`](../../reportes/semana13_ablacion_folds.csv). La diferencia es la variante menos la referencia, en todas las epicrisis evaluadas juntas.

Figura 1. Diferencia de PR-AUC de cada variante con la referencia, con su IC 95 % y el valor de cada *fold*

![Diferencia de PR-AUC de cada variante con la referencia](../../reportes/figuras/fig_semana13_ablacion.png)

Fuente: elaboración propia a partir de [`reportes/semana13_ablacion.csv`](../../reportes/semana13_ablacion.csv) y [`reportes/semana13_ablacion_folds.csv`](../../reportes/semana13_ablacion_folds.csv).

Como se aprecia en la Tabla 2 y en la Figura 1, retirar todo el texto es lo que más resta. La PR-AUC baja de 0.8534 a
0.7609, una diferencia de -0.0925, y baja en los 5 *folds*.

Entre los bloques, el que más resta al retirarlo es el de las palabras sueltas (A). Sin él, la diferencia de PR-AUC es de
-0.0211 (IC 95 %: -0.0226 a -0.0199). Le siguen el
bloque de contexto (C), con -0.0067, y los bigramas (B), con -0.0030. Los tres
cumplen la regla. La PR-AUC baja en los 5 *folds*, y la caída media supera la desviación estándar entre *folds*.

Como se aprecia en la Tabla 2, dentro del bloque C aportan según la regla dos grupos. Sin el grupo hospitalización, la diferencia es de
-0.0014, y sin el grupo atención, de -0.0009. Las dos bajan
en los 5 *folds*. Son caídas pequeñas, que equivalen al 1.5 % y al 1.0 % de lo que resta todo el texto.

Los otros tres grupos no se distinguen de la referencia según la regla. Sin el largo de la nota, la diferencia es de
+0.0001, y la PR-AUC baja en 1 de 5 *folds*. Sin el grupo paciente, la diferencia es de
-0.0002. La PR-AUC baja en 4 de 5 *folds*, pero la caída media no supera la
desviación estándar. Sin el grupo servicio, la diferencia es de -0.0001, con
3 de 5 *folds*. En los tres, el IC 95 % incluye el cero.

Ninguna variante supera a la referencia según la regla. Las diferencias de ROC-AUC van en la misma dirección que las de PR-AUC, salvo en C sin largo de la nota, donde las dos son casi cero.

### Lectura de los resultados

La suma de las diferencias de los cinco grupos de C retirados uno por uno es -0.0025. Retirar el bloque C completo resta más,
-0.0067. Se deriva que los grupos de C se sustituyen en parte. Al faltar un grupo, los demás cubren parte de
su información. Por ello, que un grupo no se distinga de la referencia no permite retirarlo junto con otros sin medirlo.

El piso de la PR-AUC es la prevalencia, 0.4864 ([`reportes/semana12_resultados.json`](../../reportes/semana12_resultados.json)).
Sobre ese piso, el modelo con solo el texto (A+B) llega a 0.8467, y el modelo con solo el contexto (C), a
0.7609. Lo que el texto suma al contexto (0.0925) es mucho mayor que lo
que el contexto suma al texto (0.0067).

La ablación es coherente con la HE1, aunque no la repite ni la reemplaza, porque no usa el *test*. La HE1 comparó en el *test* el modelo
A+B+C con el modelo C, y se cumplió el 26-11-2026. Su diferencia de ROC-AUC fue de 0.0853 (IC 95 %: 0.0785 a
0.0923). En la validación cruzada, la misma comparación de modelos da 0.0881 (IC 95 %: 0.0848 a 0.0913). Los
dos intervalos se solapan, y los dos valores difieren en 0.0028.

La semana 5 sumó bloques al *baseline* A, con la variante D0, que no retira ninguna fila del entrenamiento, y sin ajustar hiperparámetros. El bloque C sumó +0.0047 de PR-AUC y el B,
+0.0021 (README, sección de la semana 5). Con D2 y la configuración actual, B y C también restan al retirarlos, y C resta más que B. El
modelo con solo A no se midió en esta ablación.

La importancia por permutación de la semana 7 ordenó los bloques igual, con las palabras (0.1274), el contexto (0.1106) y los bigramas
(0.0331), según la Tabla 6 del README. Sus valores son mucho mayores. Como explica el README en esa misma sección, la ablación mide
cuánto pierde un modelo reentrenado sin el bloque, y la permutación, cuánto se apoya en él el modelo ya entrenado. El largo de la nota
es un ejemplo. Su permutación restó 0.0054 de PR-AUC (README, Tabla 7), y al retirarlo y reentrenar la diferencia es de
+0.0001. Una explicación compatible es que el modelo reentrenado toma esa información de otros
atributos. La ablación no permite saber de cuáles.

En eficiencia, retirar C es lo que más acorta el ajuste del clasificador entre los tres bloques. Sin C tarda
14.2 segundos por *fold*, sin B 30.4 y sin A
37.7. Las variantes que conservan A, B y casi todo C tardan de 53.1 a
70.4 segundos. Los tiempos son solo del ajuste, salen de una sola corrida y no incluyen la referencia, que no se
cronometró. En todos los casos, el ajuste toma menos de dos minutos por *fold*.

### Conclusiones actualizadas

Una vez analizados los resultados, se concluye que:

1) Los tres bloques aportan a la configuración actual según la regla. El orden es palabras sueltas, contexto y bigramas.
2) El texto aporta mucho más que el contexto. Solo el texto llega a una PR-AUC de 0.8467 y solo el contexto a
   0.7609, con un piso de 0.4864. La diferencia de ROC-AUC entre A+B+C y C es del mismo orden en la
   validación cruzada y en el *test* de la HE1.
3) Dentro del contexto aportan según la regla los grupos hospitalización y atención, con caídas pequeñas. Paciente, servicio y largo de
   la nota no se distinguen de la referencia uno por uno, y como los grupos se sustituyen en parte, retirarlos juntos exige otra medición.
4) No cambia la configuración. El resultado es coherente con la semana 5, porque B y C, retirados uno por uno de A+B+C, bajan la PR-AUC
   en los 5 *folds*. El modelo con solo A no se midió.

## 5. Análisis de errores y *slicing*

El análisis de errores por subgrupos (*slicing*) se hizo en la rama [`sprint5-semana13-slices`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana13-slices), que ya
está en GitHub. Aquí se resume, porque la asignación lo pide. El detalle, con la causa probable de cada *slice* y su evidencia, está en
la sección de la semana 13 del README (Tablas 21 a 24).

Cada *slice* se comparó con los demás valores de su misma variable, con la referencia y en las mismas 48 998 epicrisis sin etiqueta dudosa. Se consideró
problemático si el límite superior del IC 95 % de su brecha de ROC-AUC era menor que cero. Cumplieron 9 de
42 candidatos, y se eligieron los 5 de brecha más negativa (Tabla 3).

En la Tabla 3, OMED y CSURG son códigos del servicio al ingreso, tomados de la tabla `services` de MIMIC-IV. La época de
codificación indica si los diagnósticos de la hospitalización están en CIE-9 o en CIE-10, la novena y la décima revisión de la
Clasificación Internacional de Enfermedades. La familia del evento es la naturaleza del código que dio la etiqueta a cada positiva.

Tabla 3. *Slices* problemáticos elegidos en la semana 13 (validación cruzada, referencia)

| *Slice* | Tamaño | ROC-AUC | ROC-AUC de los demás valores | Brecha (IC 95 %) |
|---|---|---|---|---|
| Servicio OMED al ingreso | 4 194 epicrisis | 0.7808 | 0.8500 | -0.0692 (-0.0851 a -0.0545) |
| Familia Medicación | 7 965 positivas | 0.8173 | 0.8854 | -0.0681 (-0.0736 a -0.0624) |
| Época CIE-9 | 35 088 epicrisis | 0.8400 | 0.9003 | -0.0603 (-0.0664 a -0.0540) |
| Servicio CSURG al ingreso | 1 350 epicrisis | 0.7957 | 0.8455 | -0.0497 (-0.0727 a -0.0228) |
| Familia Sistema/Organización | 99 positivas | 0.8167 | 0.8643 | -0.0476 (-0.0923 a -0.0060) |

Fuente: elaboración propia a partir de [`reportes/semana13_slices.csv`](../../reportes/semana13_slices.csv). En las familias de evento, la
ROC-AUC es la de sus positivas frente a todas las negativas.

Como se aprecia en la Tabla 3, el servicio OMED tiene la brecha más negativa (-0.0692), seguido de la familia
Medicación (-0.0681) y de la época CIE-9 (-0.0603). La mitigación E4 entrenó un modelo propio para OMED, para CSURG y,
a sugerencia del docente, para los pacientes con paso por UCI. Ninguno cumplió la regla (Tabla 4). La época CIE-9 no tuvo E4, porque
sale de la codificación de diagnósticos y no puede ser predictor.

La ablación de este documento se midió en el total de epicrisis y no por *slice*. Por ello no dice si un grupo de atributos aporta más en
OMED o en la época CIE-9.

## 6. Ideas de mejora

La Tabla 4 reúne los experimentos de mejora que se probaron desde la semana 11, todos con los mismos 5 *folds*, la misma regla y sin
*test*. Ninguno cumplió la regla. Antes, en la semana 8, la regla adoptó una candidata de la búsqueda de hiperparámetros por una mejora
de 0.0014 en validación cruzada. Sin embargo, en el *test* su PR-AUC quedó prácticamente igual (0.8670 frente a 0.8671).

Tabla 4. Experimentos de mejora frente a la referencia (5 *folds*, sin *test*)

| Rama | Experimento | Diferencia media de PR-AUC con la referencia | *Folds* mejores | Regla |
|---|---|---|---|---|
| `sprint4-semana11-mejora-modelo` | NB-LR, otro algoritmo: regresión logística sobre la presencia de cada término multiplicada por la razón de log-conteos de *Naive Bayes* | -0.0490 | 0 de 5 | No cumple |
| `sprint4-semana11-mejora-modelo` | Fusión tardía, otra arquitectura | -0.0009 | 0 de 5 | No cumple |
| `sprint5-semana12-subgrupos` | E3: más peso a los subgrupos débiles | -0.0013 | 0 de 5 | No cumple |
| `sprint5-semana13-slices` | E4: modelo propio del servicio OMED | -0.0026 | 0 de 5 | No cumple |
| `sprint5-semana13-slices` | E4: modelo propio del servicio CSURG | -0.0008 | 1 de 5 | No cumple |
| `sprint5-semana13-slices` | E4: modelo propio del paso por UCI | -0.0054 | 0 de 5 | No cumple |
| `sprint5-logistica-vs-linearsvc` | Máquina de vectores de soporte lineal (LinearSVC) con C 1.0 | -0.0250 | 0 de 5 | No cumple |
| `sprint5-logistica-vs-linearsvc` | LinearSVC con C elegido por validación interna (0.1 en los 5 *folds*) | -0.0003 | 0 de 5 | No cumple |

Fuente: elaboración propia a partir de [`reportes/semana11_resultados.json`](../../reportes/semana11_resultados.json),
[`reportes/semana12_resultados.json`](../../reportes/semana12_resultados.json),
[`reportes/semana13_resultados.json`](../../reportes/semana13_resultados.json) y
[`reportes/semana13_adicional_resultados.json`](../../reportes/semana13_adicional_resultados.json), en esta rama, y de
`reportes/linearsvc_resultados.json` en la rama [`sprint5-logistica-vs-linearsvc`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-logistica-vs-linearsvc). Esa rama
numera su tabla y su figura como Tabla 21 y Figura 14, números que en el README de esta rama corresponden a los *slices*.

Como se aprecia en la Tabla 4, cambiar el algoritmo, la arquitectura o el peso de los subgrupos no mejoró a la referencia. Las ideas de
la Tabla 5 apuntan a las etiquetas, a la medición por fuente de la positiva y a la simplificación del bloque C. Cada una tiene una
base medida.

Tabla 5. Ideas de mejora, con su base y la forma de probarlas

| Idea | Base medida | Cómo se probaría |
|---|---|---|
| Revisar las etiquetas de las negativas con puntaje alto en OMED y CSURG | Son dos de los cinco *slices* elegidos (Tabla 3), y su modelo propio no mejoró (Tabla 4) | Leer una muestra aleatoria de sus negativas con puntaje de 0.5 o más, con el tamaño fijado antes de leer, para separar texto que se parece a un evento de un evento no codificado. No se publica texto de las epicrisis |
| Medir el desempeño de la época CIE-9 según la fuente de cada positiva | Brecha de -0.0603 frente a CIE-10 (Tabla 3). La época no puede ser predictor | ROC-AUC y sensibilidad por fuente de la positiva (A1, equivalencias en la CIE-10-CM o familias CIE-9), y revisión de la equivalencia de las familias con puntajes bajos |
| Ubicar los códigos de la familia Medicación que el texto describe poco | Brecha de -0.0681 (Tabla 3). Dar más peso a esa familia (E3) no cumplió la regla | Sensibilidad por código de origen dentro de la familia |
| Probar un bloque C sin paciente, servicio ni largo de la nota | Uno por uno no se distinguen de la referencia (Tabla 2), pero los grupos se sustituyen en parte | Una variante nueva con los tres retirados juntos, con el diseño guardado antes de calcular y la misma regla. Si no pierde, el despliegue necesita menos datos |
| Sumar epicrisis de entrenamiento | La curva de aprendizaje de la semana 8 todavía subía en el último tramo (README, sección de la semana 8) | Depende de que existan más epicrisis etiquetadas con el mismo criterio |

Fuente: elaboración propia a partir de las Tablas 2, 3 y 4 y del plan de mitigación de la semana 13 (README). A1 es el estrato de
códigos CIE con semántica causal explícita de evento adverso.

El catálogo sugiere también el “Análisis de casos exitosos y fallidos” (sección 13). Corresponde a la primera idea de la Tabla 5. No se
hizo en este entregable, porque exige leer epicrisis con una muestra fijada antes de leer.

## 7. Plan de despliegue mínimo

El catálogo pide el plan de despliegue mínimo para la semana 14, y no se incluye aquí. La ablación le deja un dato. Un modelo A+B solo
necesita el texto de la epicrisis. Uno A+B+C necesita además variables de contexto, que el proyecto calcula con siete tablas de
MIMIC-IV: patients, admissions, services, transfers, icustays, prescriptions y microbiologyevents (README, sección de la semana 5).
Sin C, la diferencia de PR-AUC es de -0.0067 (IC 95 %: -0.0080 a -0.0056).
La elección entre los dos modelos se decide en el plan de la semana 14.

## 8. Límites

- Es validación cruzada en las epicrisis de entrenamiento y no mide el *test*. Es un resultado descriptivo.
- Se retira un componente a la vez. Las combinaciones no se midieron, salvo la de todo el texto.
- Los hiperparámetros son los de la referencia y no se reajustaron en cada variante. Se mide el aporte dentro de la configuración
  actual, y una variante con menos atributos podría rendir algo más con otro valor de C.
- La ablación se hizo sobre la configuración actual y no sobre la ganadora de la semana 8.
- Se midió en el total de epicrisis y no por *slice*.
- El IC 95 % remuestrea pacientes con los modelos ya entrenados, de modo que no incluye la variación del entrenamiento. Las
  diferencias por *fold* (puntos grises de la Figura 1) mezclan esa variación con la de las epicrisis evaluadas, que cambian de un
  *fold* a otro.
- Los 5 *folds* comparten cerca de tres cuartas partes de sus filas de entrenamiento. Por ello, las diferencias por *fold* no son
  independientes, y su desviación estándar puede subestimar la variabilidad.
- Los límites de cada IC salen de 200 remuestreos y pueden variar en el cuarto decimal con otros remuestreos.
- Son nueve comparaciones, sin ajuste por multiplicidad.
- La idea de retirar juntos paciente, servicio y largo de la nota (Tabla 5) nace de estos mismos *folds*. Si se prueba en ellos, su
  resultado no será independiente del que la sugirió.
- El diseño se escribió con los resultados de las semanas 5 a 13 ya conocidos. Las cifras de la ablación no se conocían.

## 9. Evidencia y reproducción

Tabla 6. Archivos del experimento

| Archivo | Contenido |
|---|---|
| [`config/semana13_ablacion.yaml`](../../config/semana13_ablacion.yaml) | Diseño, guardado en la rama antes de calcular (*commit* f1ec803) |
| [`src/ablacion_semana13.py`](../../src/ablacion_semana13.py) | Programa de la ablación, con los dos controles (*commit* f1ec803) |
| [`logs/ablacion_semana13_prueba_20261209_193245.log`](../../logs/ablacion_semana13_prueba_20261209_193245.log) | Prueba corta: un *fold*, dos variantes y 6 000 filas de entrenamiento. Sus cifras no se usan |
| [`logs/ablacion_semana13_20261209_193325.log`](../../logs/ablacion_semana13_20261209_193325.log) | Corrida completa: controles y resultados por *fold* (41.3 minutos). La huella del diseño es 8a95b031208a |
| [`reportes/semana13_ablacion.csv`](../../reportes/semana13_ablacion.csv) | Tabla 2 |
| [`reportes/semana13_ablacion_folds.csv`](../../reportes/semana13_ablacion_folds.csv) | Atributos, segundos, PR-AUC y ROC-AUC de cada variante en cada *fold* |
| [`reportes/semana13_ablacion_resultados.json`](../../reportes/semana13_ablacion_resultados.json) | Resumen, controles y regla aplicada |
| [`reportes/figuras/fig_semana13_ablacion.png`](../../reportes/figuras/fig_semana13_ablacion.png) | Figura 1 |
| [`notebooks/11_sprint5_semana13_ablacion.ipynb`](../../notebooks/11_sprint5_semana13_ablacion.ipynb) | Cuaderno que lee los resultados, sin entrenar |

Fuente: elaboración propia. Los resultados y los registros se guardaron en la rama en el *commit* fd49af8.

Para reproducir:

```bash
python src/ablacion_semana13.py            # unos 41 minutos en CPU
python src/ablacion_semana13.py --prueba   # un fold, dos variantes y 6 000 filas de entrenamiento
```

Requisitos: el `.env`, `data/processed/dataset.parquet`, las cachés de dominio y de variantes, las matrices de
`data/interim/cache_hp/confirmacion_k5_f1` a `f5` (semana 7) y los puntajes fuera de *fold* de la semana 12
(`data/interim/semana12_oof_referencia.npz`). Las matrices las arma `python src/experimentos_hp.py --solo-conteos`, y los
puntajes, `python src/analisis_subgrupos_semana12.py`. Los datos de MIMIC-IV no están en el repositorio, porque su uso se rige por el acuerdo de
PhysioNet. Versión de scikit-learn: 1.7.2.

Ramas relacionadas:
[`sprint5-semana13-slices`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana13-slices) (*slicing*, causas y mitigación),
[`sprint5-logistica-vs-linearsvc`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-logistica-vs-linearsvc) (otro clasificador con los mismos atributos),
[`sprint5-semana12-subgrupos`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint5-semana12-subgrupos) (subgrupos y E3),
[`sprint4-semana11-mejora-modelo`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/sprint4-semana11-mejora-modelo) (NB-LR y fusión tardía) y
[`he1-contraste`](https://github.com/carlosperez100/mia14-trabajo-investigacion-ii-tesis-gemses-mimic/tree/he1-contraste) (contraste de la HE1 en el *test*).
