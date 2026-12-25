# Prototipo del sistema de detección y priorización de eventos adversos

El prototipo integra en una aplicación el ciclo de gestión de los eventos adversos. Identifica el evento en la historia clínica, lo pasa a una persona que lo valida, prioriza los eventos confirmados, registra el plan de acción y verifica si el evento sigue apareciendo. La priorización se aplica a los ERSP (eventos relacionados con la seguridad del paciente) por medio de la Matriz de Priorización del modelo de Gestión Moderna de los Servicios de Salud (GEMSES), calculada según los num. 19.9 a 19.13 y el Anexo N.° 03 de la Directiva N.° 7-OGCyH-ESSALUD-2020 V.01.

La aplicación corre en la máquina del usuario, salvo la copia de demostración del servidor (sección 12). La demostración usa historias clínicas inventadas en español y un modelo entrenado con ellas, por lo que sus resultados no tienen valor clínico.

Las demás siglas de este documento son las siguientes. CIE es la Clasificación Internacional de Enfermedades, con sus revisiones 9 y 10 (CIE-9 y CIE-10). CSV es un archivo de texto con las columnas separadas por comas. HE1 y HE2 son la primera y la segunda hipótesis específicas de la tesis. HL7 FHIR R4 es un estándar de intercambio de datos clínicos (cuarta versión de *Fast Healthcare Interoperability Resources*, de *Health Level Seven*) y LOINC, un catálogo de códigos de exámenes y documentos clínicos (*Logical Observation Identifiers Names and Codes*). IPRESS es una institución prestadora de servicios de salud. MIMIC-IV es la versión IV de *Medical Information Mart for Intensive Care*, la base de la tesis. SHA-256 es la huella de un archivo, un código que cambia si el archivo cambia. UCI es la unidad de cuidados intensivos.

## 1. Flujo del sistema

Como se aprecia en la Tabla 1, cada paso tiene un responsable y una fuente para su criterio. El modelo solo propone. La decisión sobre la existencia del evento corresponde al revisor, y la Matriz se calcula únicamente con los eventos que el revisor confirmó, salvo los ERSP inventados que carga la demostración.

Tabla 1. Pasos del prototipo

| Paso | Qué hace | Quién decide | Fuente del criterio |
|---|---|---|---|
| 1. Identificar | Calcula la probabilidad de evento adverso de la historia clínica y la marca con el corte de 0.5. En la marcada, propone hasta tres Id. de Evento del Anexo N.° 02 con probabilidad de 0.5 o más. Además, cada código CIE-10 con un solo Id. de Evento equivalente propone el suyo. Si la marcada no tiene ningún código CIE de evento en el alta, la envía a la cola “Posible evento sin código” | El modelo propone, pero no decide | Plan de tesis, que define la detección como “la epicrisis sin código con probabilidad de 0.5 o más”, y Anexo N.° 02 |
| 2. Validar | Una persona confirma cada evento identificado, con su Id. de Evento, proceso, servicio y fecha, o no lo confirma y registra el motivo. El registro detallado con el manual de anotación v2 sigue en la misma pestaña: cita literal, gravedad, nexo, categoría ERSP y adjudicación de los dudosos y de los eventos centinela | El revisor | Directiva, num. 19.5 a 19.7, y manual de anotación v2 de la tesis (§1.2 a §5) |
| 3. Priorizar | Agrupa los ERSP confirmados por proceso e Id. de Evento, hace el corte de 15 días, calcula los índices y asigna el nivel de gestión, el responsable y el comité | Cálculo sobre los eventos confirmados | Directiva, num. 19.9 a 19.13 y Anexo N.° 03 |
| 4. Gestionar | Registra el plan de acción de cada grupo con los campos del Anexo N.° 04 (qué, cómo, quién, cuándo, dónde, por qué, cuánto, objetivo, indicador, basal y meta). Calcula el plazo para presentarlo, de 10 días hábiles desde el corte, y el de ejecución, de 2, 3 o 4 meses según el nivel. El plan solo se cierra como gestionado con su sustento | El responsable del nivel de gestión | Directiva, num. 21.3, 21.5, 21.6 y 21.8 y Anexo N.° 04 |
| 5. Verificar y proyectar | Cuenta por trimestre los ERSP de cada evento y servicio y señala el que persiste. Verifica cada plan cerrado en los tres meses siguientes a su cierre: si el evento reaparece, la gestión no fue efectiva. Proyecta los ERSP a 3, 6 y 12 meses si no se hace nada, con su intervalo del 95 % | Cálculo; la lectura es del comité | La regla de verificación es un pedido del autor del 11 de diciembre de 2026 y la Directiva no la fija. La proyección es una regresión de Poisson sobre la serie mensual |

Fuente: elaboración propia a partir de la Directiva N.° 7-OGCyH-ESSALUD-2020 V.01 (EsSalud, 2020), del manual de anotación v2 y del plan de tesis.

Los pasos 1 a 3 corresponden a la detección, la revisión y la priorización de la tesis. La tesis evaluó los dos primeros con sus hipótesis y aplicó el tercero en forma exploratoria. Los pasos 4 y 5 y el aprendizaje por tandas (sección 14) se agregaron en el prototipo y la tesis no los evaluó.

La aplicación abre en la pestaña Inicio, que presenta las cinco etapas y los servicios. Cada etapa muestra su conteo y abre su pestaña. De los servicios se muestran hasta ocho, los que tienen más ERSP confirmados en los últimos 12 meses, cada uno con su imagen, ese número y su evento más frecuente. Los conteos salen de los mismos datos del tablero.

La pestaña Tablero reúne el ciclo en una sola vista. Muestra los eventos identificados, validados y confirmados, la Matriz vigente con sus niveles Verde, Amarillo y Rojo (num. 19.12), los planes en ejecución y vencidos, los grupos gestionados y la gestión efectiva o no efectiva. La proyección necesita al menos 6 meses de serie y 8 ERSP; con menos, la aplicación lo dice y no proyecta.

## 2. Cómo ejecutar la demostración

Los comandos se ejecutan desde la raíz del repositorio con Python 3.13. La aplicación atiende solo en la dirección local de la máquina, según `prototipo/.streamlit/config.toml`, que Streamlit lee desde la carpeta de la aplicación aunque se arranque desde otra carpeta, y queda disponible en el navegador en http://127.0.0.1:8501.

1) Instalar las dependencias.
   ```bash
   pip install -r prototipo/requirements.txt
   ```
2) Entrenar el modelo de demostración con 600 historias clínicas inventadas en español, de las cuales 302 tienen un evento. El mismo comando entrena el modelo que propone el Id. de Evento, con 13 eventos del Anexo N.° 02. Toma unos segundos.
   ```bash
   python -m prototipo.modelo_demo
   ```
3) Iniciar la aplicación y abrir http://127.0.0.1:8501 en el navegador.
   ```bash
   streamlit run prototipo/app.py
   ```
4) En la pestaña Inicio o en la barra lateral, pulsar “Cargar la demostración completa”, que carga las 10 historias clínicas inventadas, 100 más al azar y un historial inventado de 24 meses con planes de acción. También se pueden cargar por separado, en “Más opciones de demostración” de la barra lateral. En la interfaz, cada caso se llama “historia clínica”, porque reúne la epicrisis, las 18 variables de la hospitalización y los códigos CIE del alta; por eso los botones dicen “historias clínicas inventadas”. El botón de la tanda al azar solo se activa con el modelo de demostración, y las cargas de demostración no reemplazan un identificador que un usuario ya cargó. También se puede cargar una tanda de 100 epicrisis inventadas al azar, que cambia con cada clic y reemplaza a la anterior. Esas epicrisis salen de la misma plantilla del entrenamiento, no llevan códigos CIE y no sirven para medir el desempeño del modelo.
5) En “2 · Validar”, confirmar o no confirmar cada evento identificado. Al no confirmar, el motivo es obligatorio.
6) En “3 · Priorizar”, revisar la Matriz con la fecha de corte del día y descargarla en CSV o en Excel. Si no se configuró la tabla local de impactos (sección 10, limitación 5), antes se valoran los cuatro impactos de cada evento en la tabla que muestra la misma pestaña.
7) En “4 · Gestionar”, registrar el plan de acción de un grupo de la Matriz y su avance. En “5 · Verificar y proyectar”, revisar si el evento persiste, si la gestión fue efectiva y la proyección a 3, 6 y 12 meses.
8) En “Aprendizaje”, cargar una tanda de historias de práctica, validarlas, entrenar la versión candidata y decidir si reemplaza a la que está en uso (sección 14).

La base de datos, la bitácora y los modelos se guardan en la carpeta local del prototipo, que por defecto es `~/.mia14_prototipo` y se puede cambiar con la variable PROTOTIPO_DATOS del `.env`. De esta manera, ninguno de esos archivos entra al repositorio.

## 3. Epicrisis y ERSP inventados de la demostración

Las 10 epicrisis de `prototipo/datos_demo/epicrisis_demo.csv` se redactaron para la demostración y no corresponden a ningún paciente. Como se aprecia en la Tabla 2, cubren casos con evento y sin él, con código de evento y sin código, y un caso con una explicación competidora que el revisor debe rechazar.

Tabla 2. Epicrisis inventadas y resultado esperado de la revisión

| Historia | Caso | Códigos CIE-10 | Cola con el modelo de demostración | Id. de Evento que propone el sistema | Resultado esperado de la validación |
|---|---|---|---|---|---|
| DEMO-01 | Artroplastia de cadera con caída en el hospital y fractura de radio | M16.11; Z96.641; I10 | Posible evento sin código | 202 | 202 · Caída de paciente |
| DEMO-02 | Insuficiencia cardíaca sin evento | I50.23; I25.5 | No marcada | Ninguno | Sin evento |
| DEMO-03 | Lesión renal aguda atribuida a la vancomicina | L03.115; N17.9; E11.9 | Posible evento sin código | 7021 | 7021 · Reacción adversa al medicamento |
| DEMO-04 | Colecistectomía laparoscópica con infección de la herida operatoria | K80.20; T81.41XA; B95.61 | Marcada, con código de evento | 604 | 604 · Infección del sitio quirúrgico superficial |
| DEMO-05 | Choque séptico con lesión renal aguda multifactorial | R65.21; N17.9; B96.20 | Posible evento sin código | 7021 y 602 | No se confirma: explicación competidora (R-11, nexo C2) |
| DEMO-06 | Neumotórax tras la colocación de un catéter venoso central | K26.4; D62 | Posible evento sin código | 8016 | 8016 · Neumotórax |
| DEMO-07 | Artroplastia de rodilla sin complicaciones | M17.12; Z96.652 | No marcada | Ninguno | Sin evento |
| DEMO-08 | Úlcera por presión sacra en estadio 3 adquirida en el hospital | J44.1; Z99.81 | Posible evento sin código | 2018 y 2017 | 2018 · UPP III |
| DEMO-09 | Dosis duplicada de insulina glargina con hipoglucemia | E11.621; L08.9; E11.649 | Posible evento sin código | 705 | 705 · Dosis o frecuencia errónea |
| DEMO-10 | Fractura del cuello femoral con anafilaxia a la cefazolina | S72.001A; T88.6XXA; Z88.1 | Marcada, con código de evento | 7021 | 7021 · Reacción adversa al medicamento |

Fuente: elaboración propia. La cola y el Id. de Evento son los que asignaron los modelos de demostración en español en la prueba del 11 de diciembre de 2026.

Asimismo, el botón del historial carga 289 ERSP inventados de 24 meses, de 10 grupos de evento y servicio con tendencias distintas, y cinco planes de acción. Las fechas se cuentan hacia atrás desde el día de la carga. Con la carga del 11 de diciembre de 2026, dos planes resultaron efectivos, uno no efectivo, uno vencido sin verificación y uno en ejecución. Cada vez que se pulsa, el botón reemplaza el historial que se cargó antes, para no duplicar la frecuencia de ningún grupo.

## 4. Detección por lote

La detección también se puede ejecutar sin la interfaz sobre un CSV con las columnas del contrato. La salida tiene una fila por epicrisis válida y no repite el texto, mientras que la consola solo muestra conteos, identificadores y motivos de rechazo.

```bash
python -m prototipo.lote entrada.csv salida.csv --guardar
```

Con `--guardar`, las epicrisis y sus detecciones se registran en la base local para revisarlas en la interfaz, y con `--reemplazar` se reemplazan las epicrisis que ya existían, lo cual reinicia su revisión y queda en la bitácora. El lote usa el mismo modelo que la aplicación, incluida la versión aprendida que esté en uso. Por otra parte, `--modelo` indica otro modelo con su ficha, el cual solo se abre si también se indica su huella SHA-256 esperada con `--sha256`. Sin `--modelo`, `--sha256` exige que esa sea la huella del modelo en uso.

La epicrisis que no cumple el contrato no detiene el lote, ya que se informa en la consola con su motivo y con su identificador o, si este no es válido, con su número de fila. En cambio, un identificador válido repetido detiene el lote antes de calcular, porque no se sabría a qué epicrisis corresponde cada detección.

Además del CSV, la pestaña “1 · Identificar” recibe historias clínicas por dos vías de interoperabilidad. La primera es un Bundle de HL7 FHIR R4 con los recursos Encounter, Patient, Condition (CIE-10, CIE-10-CM o CIE-9-CM), DocumentReference o Composition (resumen de alta, LOINC 18842-5) y MedicationRequest. La pestaña ofrece un Bundle de ejemplo con las 10 historias inventadas.

La segunda es una consulta a una base de datos de historias clínicas. Solo se aceptan consultas SELECT o WITH, la base SQLite se abre en modo de solo lectura y otros motores se conectan con SQLAlchemy. En el servidor solo se ofrece la base de demostración.

En las tres vías manda el dato estructurado de la fuente, y el texto completa lo que falta. En la entrada de una sola historia nadie llena variables a mano: se toman del texto y lo que no consta no se considera. Por último, los ERSP confirmados se exportan como un Bundle de HL7 FHIR R4 con un recurso AdverseEvent por evento, con el código del Anexo N.° 02 en un sistema de codificación local.

## 5. Contrato de entrada y salida

La Tabla 3 resume el contrato del detector (versión 1.2), el cual se valida antes de calcular cualquier probabilidad. La epicrisis que no lo cumple no se procesa, y la aplicación informa el motivo sin detener el resto del lote.

Tabla 3. Contrato de entrada y salida del detector

| Campo | Contenido | Regla |
|---|---|---|
| id_epicrisis | Identificador que asigna el usuario | De 1 a 64 letras, dígitos, guiones, guiones bajos o puntos. El contrato pide no usar un identificador de MIMIC-IV, lo cual queda a cargo del usuario, porque la aplicación no lo comprueba |
| texto | Epicrisis en el idioma del modelo: español con el modelo de demostración e inglés con el modelo local de MIMIC-IV | De 100 a 100 000 caracteres. El mínimo es el largo con que se armó el corpus de entrenamiento y se cuenta sin los espacios de los bordes. El máximo se cuenta sobre el texto completo, que es lo que procesa el detector. La epicrisis más larga del corpus tiene 58 156 caracteres, la historia de 100 000 respondió en 101 ms en la prueba de carga de la semana 15, y 100 000 era el tope que ya aplicaba la lectura desde una base. En el servidor de demostración, el cuadro de texto de la pantalla admite hasta 20 000 caracteres |
| 18 variables de la hospitalización | Edad, horas en emergencia, número de servicios, estancia, traslados, unidades, días en UCI, medicamentos y cultivos; sexo, tipo de ingreso, procedencia, seguro, servicio al ingreso y al alta, y destino al alta; paso por un servicio quirúrgico y por UCI | Opcionales. Si la fuente no las trae, se toman del texto cuando este las consigna, y lo que no consta no se considera. Las numéricas deben ser números finitos y no negativos, y las de paso valen 0 o 1. El faltante se imputa igual que en el entrenamiento, y la categoría que el modelo no vio pasa a la categoría infrecuente, si el codificador la formó, o se codifica con ceros |
| codigos_cie y version_cie | Códigos CIE del alta, separados por punto y coma, y su versión | La versión vale 10 por defecto, o 9 |
| Salida | Probabilidad, marca, indicador de “sin código”, cola, códigos de evento, Id. de Evento propuestos con su probabilidad, corte, huella SHA-256 y tipo del modelo, versión del contrato, fecha y hora | No repite el texto de la epicrisis |

Fuente: elaboración propia a partir del contrato del detector.

## 6. Modelo local entrenado con MIMIC-IV

El modelo local se entrena con MIMIC-IV, solo en la máquina donde están los datos, y con la configuración actual, que es la del lote de la revisión ciega y la de la HE1. Dicha configuración, registrada en la sección `he1_estratos` de `config/config.yaml`, comprende la variante D2 con los bloques A+B+C, la regresión logística con C de 1.0 y pesos balanceados, y los bloques A y B de 20 000 términos con frecuencia mínima de 3 epicrisis y *sublinear_tf*.

Las filas de entrenamiento se eligen con `--filas`. Con `todo` se usan las epicrisis que la variante D2 conserva en todo el corpus, que según el plan de tesis son 61 319 y con las cuales se reentrenó el modelo adoptado que marcó las detecciones de la HE2. Con `train` se usan solo las filas D2 de *train*, como en el modelo de la HE1.

```bash
python -m prototipo.entrenar_local --datos "<repositorio de trabajo>/data" --filas todo
```

El script guarda el modelo y su ficha, por defecto, en la carpeta local del prototipo, fuera del repositorio, cuyo `.gitignore` excluye además todo archivo `.joblib` y toda ficha de modelo. Al terminar, imprime las dos líneas que se copian al `.env`, es decir, PROTOTIPO_MODELO y PROTOTIPO_MODELO_SHA256.

A partir de ese momento, la aplicación usa el modelo local en lugar del de demostración y solo lo abre si su huella SHA-256 coincide con la de su ficha y con la fijada en el `.env`. Sin la huella fijada en el `.env`, el modelo local no se abre.

A criterio del autor, los modelos entrenados no se publican, dado que su vocabulario proviene de las notas de MIMIC-IV y publicarlos equivaldría a compartir parte de los datos. El uso de esos datos se rige por la licencia y el acuerdo de uso de datos (DUA) de PhysioNet, y por ello el repositorio solo contiene el código que entrena los modelos.

## 7. Criterios aplicados donde las fuentes no resuelven

En el cálculo de la Matriz, la Directiva deja abiertos algunos puntos o los resuelve de forma distinta en su texto y en sus anexos. Los ocho criterios que siguen los resuelven, cada uno con su rótulo de derivación o de criterio del autor, y se muestran también en la pestaña de priorización de la aplicación.

1) A criterio del autor, se aplica el texto del num. 19.11 a y f, que dice “entre”, y no la fórmula impresa en el Anexo N.° 03 (“B= (A+Σa)” e “I= H + Σh”). Es decir, B = A / ΣA e I = H / ΣH.
2) El num. 19.11 a pone las dos sumatorias en una oración que termina “en el último semestre, en el mismo proceso donde se identificó el ERSP”, de lo cual se deriva que esa ventana se aplica a las dos. A criterio del autor, el semestre son los 6 meses que terminan en la fecha de corte y el periodo de corte, los 15 días que terminan en ella.
3) Del num. 19.10 (“de los ERSP Notificados en dicho periodo”) se deriva que las filas de la Matriz son los grupos de proceso e Id. de Evento con al menos un ERSP en el periodo de corte. En cambio, A y ΣA cuentan todo el semestre.
4) El num. 19.12 no dice cómo se asignan los valores que caen entre percentiles. A criterio del autor, se usa la regla J > P75 → Nivel III, P50 < J ≤ P75 → Nivel II y J ≤ P50 → Nivel I, con percentiles por interpolación lineal.
5) A criterio del autor, ΣH y los percentiles se calculan sobre las filas que se muestran, sean de todos los procesos o de uno solo.
6) Se usan los nombres del num. 19.12 (“Servicio y/o Departamentos” y “Director de la IPRESS”), aunque el Anexo N.° 03 dice “Departamentos” y “Director del establecimiento” y llama “Nivel de Riesgo” al valor de riesgo del num. 19.11 e.
7) Del num. 19.11 d, que define el impacto como “la sumatoria de todas las ponderaciones obtenidas”, se deriva que G es la suma ponderada de C, D, E y F, fórmula que el Anexo N.° 03 imprime como “G=(cx0.4)+(dx0.20)+(ex0.15)+(fx0.25)”. El “Impacto” impreso en el Anexo N.° 02 no coincide con esa suma en 230 de los 231 eventos, por lo que solo se usa en el análisis de sensibilidad. A criterio del autor, el evento con valores fuera de la escala 9, 6, 3, 1 y 0 se calcula con la suma ponderada de esos valores, tal como están impresos.
8) A criterio del autor, al igual que en el plan de tesis, la Matriz se aplica a los ERSP que confirma la revisión, aunque los num. 19.9 y 19.10 hablan de los ERSP “Notificados”.

Adicionalmente, el prototipo simplifica la revisión respecto del manual de anotación v2, aunque conserva la regla por la cual el evento centinela pasa siempre a adjudicación (§5, pasos P5 y P6). A criterio del autor, las simplificaciones son las siguientes:

1) La cita ancla se pega en un campo y se verifica contra el texto, en lugar de capturarse por selección con sus posiciones de inicio y fin (§4.1), y debe tener tres palabras o más, para evitar anclas triviales.
2) Para EC-2 y EC-3 se marcan los cuatro elementos del art. 5.4 con una sola cita, la del desenlace, en lugar de una cita por casilla (§3.2.4). Asimismo, no se verifica que la cita contenga la frase de vínculo que pide EC-1 ni el desenlace que pide EC-2.
3) La vía A o B se deduce del nexo elegido, C4 o C3, y cada evento lleva un solo Id. de Evento del Anexo N.° 02 (num. 19.5), en lugar de varias naturalezas.
4) No se registran el origen del daño ni su marcador, ni los minutos y las secciones revisadas al cerrar el caso.
5) No hay bitácoras B-1, B-2 ni B-3. El caso sin eventos anotables se cierra con su motivo (sin daño de gravedad E o mayor, C1, C2 o D3), que queda en la bitácora general sin texto, y el caso C2 no pasa a adjudicación.
6) La adjudicación de los casos dudosos y de los eventos centinela la registra cualquier revisor, y su nombre queda en la bitácora.

De igual forma, la regla de “sin código” aproxima la población de la HE2 del plan de tesis. Según el plan, ninguna de esas epicrisis tiene “filas en las tablas de la etiqueta ni códigos de las familias de causa explícita o de efecto adverso de medicamento”. Por ello, en CIE-10 un código cuenta como código de evento si empieza con un código de la equivalencia con el Anexo N.° 02, validada el 29 de octubre de 2026.

También cuenta si pertenece a las familias de causa explícita de la etiqueta o si es un efecto adverso de medicamento, mientras que en CIE-9 cuentan las cinco familias de la etiqueta. Sin embargo, a criterio del autor, el código que la equivalencia validó como “no es evento adverso” no cuenta, salvo que caiga en una de esas familias, aunque en la tesis pertenece al estrato A2 de la tabla de la etiqueta. Por consiguiente, la cola “sin código” recibe epicrisis que la población del plan excluiría, como DEMO-03, cuyo código N17.9 tiene ese estado.

## 8. Gobernanza, privacidad y seguridad

Dado que un archivo `.joblib` puede ejecutar código al abrirse, el modelo solo se abre si su huella SHA-256 coincide con todas las que exige su origen. El modelo de demostración de la carpeta local se contrasta con su ficha, el modelo local con su ficha y con la huella fijada en el `.env`, una versión aprendida con su ficha y con la huella que guarda la base, y cualquier otro modelo con su ficha y con la huella que indica el usuario.

Además, la huella se calcula sobre los mismos *bytes* que luego se abren. Por otra parte, la aplicación no muestra términos, coeficientes ni resaltados del modelo, de modo que cada caso se decide con la lectura de la epicrisis.

La aplicación atiende solo en la dirección local de la máquina (127.0.0.1) y no envía estadísticas de uso. Fuera del contenedor, se detiene si la dirección de escucha es otra, y con `prototipo/compose.yaml` el puerto se publica solo en 127.0.0.1. La copia del servidor (sección 12) es la excepción: escucha en la red interna del servidor y no publica ningún puerto. Asimismo, ante un error no controlado, el navegador muestra solo el tipo de excepción y un mensaje genérico. El mensaje completo, que podría repetir texto de la epicrisis, va solo a la consola local o, en el servidor, al registro del contenedor.

La base de datos y los modelos quedan fuera del repositorio, y la bitácora nunca guarda el texto de una epicrisis ni las citas. La bitácora registra, con su fecha, las cargas, las detecciones con los primeros 12 caracteres de la huella del modelo, las decisiones con el revisor, los planes, los cambios de versión del modelo y los borrados. Cada reemplazo de una epicrisis queda con el número de eventos y cierres borrados.

A criterio del autor, el juicio clínico no se delega al modelo. Por ello, ningún evento entra a la Matriz sin la decisión del revisor, salvo los ERSP inventados de la demostración, y los casos dudosos y los eventos centinela pasan a adjudicación.

Las reglas de bloqueo del manual impiden, entre otros casos, registrar un evento sin cita literal, con gravedad menor que E, con nexo C1 o C2, o intencional. Asimismo, los num. 19.5 a 19.7 de la Directiva describen cómo se asignan el Id. de Evento, el proceso y el servicio de cada ERSP, de lo cual se deriva que ningún evento se registra sin esos tres datos.

## 9. Contraste con el marco del autor para proyectos de salud

El marco del autor para proyectos de salud reúne cuatro criterios propios, con los cuales se contrasta toda incorporación de tecnología. Como se aprecia en la Tabla 4, el prototipo cumple parte de ellos, cubre la interoperabilidad solo en parte y deja pendiente el ensayo con revisores y con el modelo local.

Tabla 4. Contraste del prototipo con el marco del autor

| Criterio del marco del autor | Situación en el prototipo |
|---|---|
| 1. Simulación en los tres enfoques de seguridad del paciente | En el enfoque proactivo (S3), la demostración con epicrisis inventadas permite ensayar el recorrido completo antes de usarlo con epicrisis reales; falta repetir ese ensayo con revisores y con el modelo local. Los enfoques reactivo (S1) y cotidiano (S2) no aplican a esta etapa. |
| 2. Competencias no delegables a la inteligencia artificial | El juicio clínico adaptativo queda en el revisor, porque el modelo solo marca y ninguna epicrisis pasa a la Matriz sin su decisión. La alianza terapéutica, la seguridad psicológica y la paradoja tecnológica no aplican a esta etapa. |
| 3. Tres estrategias de impacto hacia 2027 | Se alinea con la seguridad integrada al proceso, por la trazabilidad de cada decisión y la analítica de los ERSP confirmados que hace la Matriz. El hospital diseñado alrededor del flujo y la experiencia con continuidad no aplican. |
| 4. Tecnología avanzada: invertir donde cambia el resultado | El problema que atiende es el evento adverso no registrado, que el plan de tesis define como el “evento confirmado en la revisión ciega en una hospitalización sin ningún código de evento adverso”. La interoperabilidad se cubre en parte: el prototipo importa historias clínicas en HL7 FHIR R4, lee bases de datos en solo lectura y exporta los ERSP como AdverseEvent, pero falta probarlo con la historia clínica electrónica de una IPRESS. La gobernanza de la inteligencia artificial comprende la privacidad, la supervisión humana y la auditoría por medio de la bitácora. Falta la validación clínica: la tesis evaluó el modelo adoptado con una revisión ciega de un solo evaluador (HE2), que no es una validación clínica independiente. |

Fuente: elaboración propia a partir del marco del autor para proyectos de salud.

## 10. Limitaciones

1) El modelo de demostración se entrenó con 600 epicrisis inventadas por plantillas y no tiene valor clínico, ya que su único fin es mostrar el recorrido del sistema.
2) El modelo de demostración trabaja en español, pero el modelo local solo admite epicrisis en inglés, como las de MIMIC-IV. Su uso con historias clínicas de EsSalud exigiría un modelo entrenado y validado con ellas.
3) La regla de “sin código” aproxima la población de la HE2, pero no la reproduce, porque las tablas de la etiqueta se arman por hospitalización con el *pipeline* de la tesis y el prototipo solo conoce los códigos que se ingresan. Por ejemplo, un código de la equivalencia validado con evento, como J18.9 (neumonía, organismo no especificado) o A41.9 (septicemia no especificada), saca la epicrisis de esa cola aunque la condición haya sido el motivo del ingreso. En ese caso, el revisor la encuentra en la cola de marcadas con código. En sentido contrario, el criterio de la sección 7 sobre los códigos validados como “no es evento adverso” deja en la cola epicrisis que la población del plan excluiría.
4) La sugerencia de Id. de Evento sale de la equivalencia y no indica si la condición estaba presente al ingreso, por lo que el revisor la confirma o la cambia.
5) La tabla de impactos del Anexo N.° 02 no está en el repositorio, y sin ella el usuario valora los cuatro impactos de cada evento con la escala del num. 19.11 b. Además, la tabla extraída del Anexo N.° 02 trae un evento, el 6024, con valores fuera de esa escala, cuyo impacto se calcula con la suma ponderada de esos valores (sección 7, criterio 7) y se señala en pantalla.
6) La fecha de cada ERSP es la que registra el revisor, que por defecto es la del día, y con ella se decide si el ERSP entra al periodo de corte y al semestre.
7) Con pocos grupos, los percentiles casi no separan los niveles. Por ello, a criterio del autor, la aplicación avisa cuando la Matriz tiene menos de cuatro grupos, aunque la Directiva no fija un mínimo.
8) La imagen del Dockerfile corre en el servidor de demostración con `compose.vps.yml`. El archivo `compose.yaml`, para una máquina local, no se probó, porque la de desarrollo no tiene Docker.
9) El modelo inicial que propone el Id. de Evento conoce solo los 13 eventos de la plantilla de demostración, que son los mismos de las historias de práctica. Una versión aprendida conoce además los que se confirmaron en las historias decididas. Con historias reales haría falta entrenarlo con eventos confirmados.
10) Las variables se toman del texto con reglas sobre encabezados y frases habituales, como “Servicio:”, “Destino al alta:” o “Mujer de 78 años”. Una redacción distinta puede quedar sin leer, y entonces esa variable no se considera.
11) La proyección supone que la tendencia observada sigue igual. No incluye estacionalidad, y con menos de 6 meses de serie o menos de 8 ERSP no se calcula. Tampoco se calcula si los ERSP caen en menos de 3 meses distintos o si la tendencia ajustada los multiplica o divide por más de 10 en un año, porque en la prueba una serie con 8 ERSP en un solo mes llegó a proyectar 16 495 ERSP en 12 meses.
12) El plazo de 10 días hábiles se cuenta de lunes a viernes y no descuenta los feriados. En una semana con feriado, el límite real es posterior al que muestra la aplicación.
13) En SQLite, la consulta a la base de historias clínicas se detiene a los 15 segundos. En todos los motores, la consulta se rechaza entera si alguna historia pasa de 100 000 caracteres, porque eso indica que no devuelve epicrisis; en las demás entradas, solo se rechaza esa historia. En otros motores, la solo lectura y el tiempo máximo dependen de la cuenta con que se conecta, que debe ser una cuenta que solo pueda leer.
14) El aprendizaje por tandas se probó solo con historias inventadas y decisiones simuladas. Sus límites están en la sección 14.
15) El modelo usa el largo del texto, y un salto de línea ocupa dos caracteres en Windows y uno en Linux. Por ello, el mismo texto puede dar otro puntaje según de dónde venga: DEMO-02 da 0.481 con los de Windows y 0.449 con los de Linux. En las 400 historias reservadas de la sección 14, el puntaje cambió en promedio 0.02, y 12 pasaron al otro lado del corte. La demostración usa siempre los mismos saltos, de modo que sus puntajes no cambian de una computadora a otra. En los demás textos falta unificarlos antes del cálculo.
16) El puntaje de una historia también depende de las variables que se conocen. La demostración completa las trae en su archivo. En “1 · Identificar”, en cambio, salen del texto, y DEMO-02 da 0.465. En los ejemplos, la página muestra los dos puntajes.
17) La biblioteca de la interfaz, Streamlit, trae en inglés el calendario de las fechas y las etiquetas de los botones de las tablas. El cargador de archivos y la ayuda de los campos de texto se pusieron en español.

## 11. Estructura y pruebas

```
prototipo/
 ├── app.py               # interfaz (Streamlit): inicio, tablero, identificar, validar, priorizar, gestionar, verificar, aprendizaje y acerca del sistema
 ├── vistas_ciclo.py      # pantallas de inicio, el tablero, la validación, la gestión y la verificación
 ├── vista_aprendizaje.py # pantalla del aprendizaje por tandas
 ├── aprendizaje.py       # aprendizaje por tandas: ejemplos, versión candidata, comparación, aprobación y vuelta atrás
 ├── practica.py          # historias inventadas de práctica y las 400 reservadas para comparar versiones
 ├── diseno.py            # aspecto de la interfaz: portada, encabezados, tarjetas, avisos y autoría de las imágenes
 ├── diseno.css           # estilos: colores, tipografías y tamaños para computadora y celular
 ├── static/              # emblema, tipografías y licencias; aquí van también las fotos, que no están en el repositorio (carpeta pública, sin datos)
 ├── ciclo.py             # plazos de los num. 21.3 y 21.6, persistencia por trimestre, verificación y proyección
 ├── anexo02_texto.py     # modelo que propone el Id. de Evento del Anexo N.° 02 a partir del texto
 ├── extraccion.py        # variables de la hospitalización tomadas del texto
 ├── interoperabilidad.py # HL7 FHIR R4 de entrada y salida, y lectura de bases de historias clínicas
 ├── contrato.py          # contrato de entrada y salida del detector (versión 1.2)
 ├── detector.py          # carga de los modelos con verificación de la huella y cálculo de la probabilidad
 ├── texto_compartido.py  # el texto se separa en palabras una vez para todos los vectorizadores, comprobado al cargar
 ├── codigos.py           # regla de “sin código”: familias de la etiqueta y equivalencia validada
 ├── revision.py          # criterios y reglas de bloqueo del manual de anotación v2
 ├── gemses.py            # Matriz de Priorización (num. 19.9 a 19.13 y Anexo N.° 03)
 ├── catalogo.py          # 231 eventos del Anexo N.° 02, procesos del num. 19.6 y tabla local de impactos
 ├── almacen.py           # base SQLite local y bitácora sin texto clínico
 ├── lote.py              # detección por lote desde la línea de comandos
 ├── entrenar_local.py    # entrenamiento del modelo local con MIMIC-IV, solo en la máquina del investigador
 ├── modelo_demo.py       # epicrisis y ERSP inventados, y modelo de demostración
 ├── rutas.py             # carpeta local y variables del .env
 ├── datos_demo/          # las 10 epicrisis inventadas
 ├── .streamlit/          # config.toml: atiende solo en 127.0.0.1, sin estadísticas de uso, y colores de la interfaz
 └── requirements.txt, Dockerfile, compose.yaml y compose.vps.yml
tests/                    # 223 pruebas (pytest)
```

Las 223 pruebas se ejecutan con `python -m pytest tests` y cubren el cálculo de la Matriz con un ejemplo calculado a mano, la regla de “sin código”, el contrato y las reglas de bloqueo de la revisión. Asimismo, cubren el almacén con su bitácora, la verificación de la huella del modelo según su origen, el modo servidor, la tanda de epicrisis al azar y la detección por lote de punta a punta, con un modelo pequeño que se entrena durante la prueba. También cubren el ciclo de gestión: el generador en español, el modelo del Id. de Evento, la validación, los planes y sus plazos, la persistencia por trimestre, la proyección, las variables tomadas del texto y la entrada y salida FHIR y por base de datos. Una parte reproduce los casos que halló la auditoría del 11-12-2026, como las negaciones de UCI, el tablero sin Id. de Evento y las series con ERSP concentrados. Otra comprueba que el texto compartido da exactamente las mismas probabilidades que el *pipeline* original, con y sin el modelo del Id. de Evento, que el detector la usa solo si cubre los modelos cargados, y que el texto de más de 100 000 caracteres se rechaza sin leerlo. Las 34 del aspecto comprueban que cada imagen tiene autoría, que la página funciona también sin las fotos, que no pide archivos a otros sitios, que lo que escribe una persona o trae un archivo se muestra sin formato ni enlaces, que el aviso de privacidad se ve, que cada pestaña muestra su contenido y que los conteos de Inicio son los del tablero. De las 100 del archivo del aprendizaje, dos comprueban que la demostración da los mismos puntajes en cualquier computadora y que la página los muestra cuando se detecta un ejemplo por separado. Las otras 98 comprueban qué enseña cada decisión, que las historias de práctica no cuentan ni crean un ERSP y que la candidata y su comparación dan lo mismo si se calculan aparte. También comprueban que solo una persona con nombre y razón aprueba una versión, que nadie aprueba en la página una que no vio, que dos personas que actúan a la vez no se contradicen y que se puede volver atrás. Además, comprueban que no entra en uso una versión cuyos archivos faltan, cambiaron o no se pueden abrir, que el borrado total no deja el texto en la base y el recorrido completo en la página. Para usar un contenedor, se ejecuta `docker compose -f prototipo/compose.yaml up --build` desde la raíz, opción que no se probó.

## 12. Demostración en el servidor

Para mostrar el recorrido sin instalar nada, el prototipo puede correr en un servidor con el archivo `prototipo/compose.vps.yml`. Esa copia usa la misma imagen del `Dockerfile` y fija la variable PROTOTIPO_SERVIDOR en 1. Se presenta como un módulo de GEM·VigIA y atiende en una ruta del mismo dominio, por ejemplo `/tesis/`, que se fija con PROTOTIPO_RUTA.

En ese modo, la aplicación solo abre el modelo de demostración y sus versiones aprendidas (sección 14), aunque el `.env` fije el modelo local. Lo comprueba por la ruta y por el tipo que declara la ficha (`prototipo/rutas.py` y `prototipo/detector.py`). Además, muestra un aviso para que no se ingresen epicrisis ni datos de pacientes reales, ni notas de MIMIC-IV, y limita el texto y los archivos que se pueden cargar. El modelo entrenado con MIMIC-IV no se publica, y no se montan la carpeta `data/` ni la del modelo local.

La copia no publica ningún puerto. El proxy Traefik del servidor la atiende por HTTPS y pide un usuario y una contraseña propios antes de abrirla. Su regla pide la ruta completa y tiene prioridad sobre la de GEM·VigIA, que atiende el resto del dominio. La copia no comparte base, sesión de usuario ni código con GEM·VigIA. Sí comparte el origen del navegador, por lo que Traefik le agrega cabeceras de seguridad propias. El dominio y la contraseña cifrada se fijan en un archivo de variables que queda fuera del repositorio. Todos los usuarios con acceso comparten la misma base, de modo que lo que uno carga lo ven los demás. Si dos personas actúan a la vez, la segunda espera a que termine la primera y parte de lo que esta dejó. Por ello, en este modo la barra lateral ofrece además un botón que borra todo lo cargado, incluidas las versiones aprendidas, y reescribe el archivo de la base para que no quede el texto borrado. Si la copia atiende en una ruta del dominio, la barra lateral también enlaza la página de inicio de GEM·VigIA.

La tabla de impactos del Anexo N.° 02 tampoco está en el repositorio. Para que la Matriz calcule los impactos sin valorarlos a mano, el CSV se copia al volumen de datos y su ruta se fija en PROTOTIPO_IMPACTOS_CSV, dentro del mismo archivo de variables. La pestaña de priorización muestra la huella SHA-256 del archivo que usa. Sin esa variable, la copia del servidor pide valorar los cuatro impactos, como la copia local.

En el servidor, la copia se levanta desde la raíz del repositorio:

```bash
docker compose --env-file /opt/mia14-prototipo.env -f prototipo/compose.vps.yml up -d --build
```

Dos pruebas verifican que, en este modo, solo se abre el modelo de demostración, aunque se indiquen la ruta y la huella del modelo local o se ponga otro modelo en la ruta del de demostración. Otra verifica el borrado total, y dos más, que una versión aprendida se abre solo con la huella que guarda la base y que el borrado total la elimina.

## 13. Imágenes y tipografías

La interfaz usa 15 imágenes de Pixabay, una para la portada, cinco para las etapas y nueve para los servicios. Son referenciales y no muestran a pacientes, personal ni establecimientos relacionados con los datos. Se recortaron y se igualó su color, y en tres de ellas se borraron o difuminaron los nombres y las etiquetas de los equipos. El autor y el número de cada una están en “Acerca del sistema” y en `prototipo/diseno.py`.

Las fotos no están en el repositorio. La licencia de contenido de Pixabay permite usarlas en la aplicación, pero no distribuirlas sueltas, y precisa que recortarlas o cambiarles el color no cambia esa condición (Pixabay, 2026). Por ello, `.gitignore` las excluye y cada instalación las guarda en `prototipo/static/img/`. En el servidor, se copian a esa carpeta antes de construir la imagen. Sin ellas, la aplicación funciona igual y muestra un panel con el emblema en el lugar de cada una.

Las tipografías son EB Garamond e Inter, con la licencia SIL Open Font License 1.1, y sí están en `prototipo/static/`. La página no pide archivos a otros sitios. El detalle está en `prototipo/static/LICENCIAS.md`.

## 14. Aprendizaje por tandas

El modelo de demostración puede aprender de lo que las personas deciden en “2 · Validar”. No cambia solo. Se reúne una tanda de historias decididas, se entrena una versión candidata y se compara con la que está en uso. Una persona la aprueba o la rechaza. El recorrido está en la pestaña “Aprendizaje” y el cálculo, en `prototipo/aprendizaje.py`.

Este aprendizaje se agregó en el prototipo y la tesis no lo evaluó. Solo actúa sobre el modelo de demostración y está hecho para historias clínicas inventadas. Con el modelo local de MIMIC-IV queda apagado. La Tabla 5 resume los pasos.

Tabla 5. Pasos del aprendizaje por tandas

| Paso | Qué se hace | Regla |
|---|---|---|
| 1. Reunir decisiones | Se reúnen las historias clínicas con todos sus eventos decididos | Se necesitan 10 historias nuevas o más, de las que enseñan |
| 2. Entrenar una candidata | Se entrenan otra vez, desde cero, el modelo que marca las historias y el que propone el Id. de Evento. Se usan las 600 historias iniciales y todas las decididas | En el modelo que marca, cada historia decidida pesa 5 veces lo que una inicial. Se probaron 1, 3, 5 y 10, y se tomó un valor intermedio, sin buscar el mejor. En el que propone el Id. de Evento, todas pesan lo mismo |
| 3. Comparar | Las dos versiones se miden en las mismas 400 historias reservadas, que ninguna usó para aprender | Hay cuatro medidas del modelo que marca y una del que propone el Id. de Evento. Se lee “mejora” o “empeora” solo si el intervalo de confianza del 95 % de la diferencia no incluye el cero |
| 4. Decidir | Una persona aprueba o rechaza la candidata | Escribe su nombre y su razón. Si una medida empeora, declara que lo sabe |

Fuente: elaboración propia a partir de `prototipo/aprendizaje.py`.

No todas las decisiones enseñan. Las reglas son las siguientes:

1) Enseña que hay evento la historia con al menos un evento confirmado. Si otro de sus eventos ya estaba notificado, también se aprende de ese.
2) Enseña que no lo hay la historia sin eventos confirmados cuyo motivo lo dice. Esos motivos son cuatro: no hay daño de gravedad E o mayor, el daño se atribuye a la enfermedad de base o ya estaba al ingreso, el daño era parte del plan, o el texto no describe ningún evento adverso de esa hospitalización.
3) No enseña la historia sin eventos confirmados cuyo motivo no dice si hubo uno. Es el caso del vínculo posible entre el daño y la atención (nexo C2 del manual de anotación), del evento equivocado sin que se agregue el correcto, del ya notificado y de “Otro”. Tampoco enseñan la historia con un evento pendiente, la que tiene un evento confirmado que después se anuló en el registro detallado ni los textos iguales con decisiones distintas.
4) Las historias que cargó un usuario solo enseñan si una persona declara, en cada versión, que son inventadas. El sistema no puede comprobarlo.

También se valida una muestra al azar de historias no marcadas, que es la cuarta parte de lo que se valida en cada tanda de práctica. Sin ella, el modelo solo aprendería de lo que él mismo marcó. Su efecto se midió aparte, con la tanda 1. Al aprender solo de las 41 marcadas, la sensibilidad fue de 85.5 %. Al agregar las 14 de la muestra, fue de 89.1 %, es decir, 3.6 puntos más (intervalo de confianza del 95 %: de 0.5 a 7.0). Frente al 87.6 % del modelo inicial, ninguna de las dos mostró una diferencia clara.

El peso también se probó con la tanda 1. Con 1, 3, 5 y 10, la sensibilidad fue de 90.7 %, 88.6 %, 89.1 % y 89.1 %, y el valor predictivo positivo, de 78.8 %, 79.9 %, 80.8 % y 81.1 %. Una prueba de `tests/test_aprendizaje.py` vuelve a calcular estas cifras y las de la muestra.

Las historias de práctica se escriben en `prototipo/practica.py`, en tandas de 60, y traen dos dificultades que el modelo inicial no conoce. La primera es un daño que el paciente ya traía al ingreso, el cual no es un evento de esa hospitalización. La segunda es un evento escrito con otras palabras. Estas historias no cuentan en Inicio, en el Tablero ni en la Matriz, y sus decisiones no crean un ERSP.

Ninguna de las 400 historias reservadas entra al entrenamiento, pero todas salen de la misma plantilla. En las dos dificultades usan frases distintas de las de las tandas, aunque comparten palabras con ellas. Además, de las 193 con evento, 136 usan las frases de evento con que se escribieron las 600 iniciales. Por ello, la comparación no prueba que el modelo acierte con textos distintos.

La Tabla 6 muestra las tres primeras tandas, sin escoger las mejores. Las decisiones las simuló el sistema con la respuesta que ya traen las historias inventadas. No las tomó una persona. Por ello, estas cifras muestran que el recorrido funciona y no miden el desempeño con historias reales.

Tabla 6. Tres tandas de práctica con decisiones simuladas, medidas en las 400 historias reservadas (193 con evento)

| Versión | Historias decididas que se agregaron a las 600 iniciales | Sensibilidad (de 193) | Valor predictivo positivo | Marcadas por error: el daño ya venía al ingreso (de 157) | Eventos escritos con otras palabras que detecta (de 57) | Primer Id. de Evento propuesto correcto (de 193) |
|---|---|---|---|---|---|---|
| Modelo inicial | 0 | 87.6 % | 71.3 % | 43.3 % | 63.2 % | 71.5 % |
| Versión 1 | 55 | 89.1 % | 80.8 % (mejora) | 26.1 % (mejora) | 70.2 % | 75.6 % (mejora) |
| Versión 2 | 103 | 90.7 % | 85.4 % (mejora) | 19.1 % (mejora) | 75.4 % | 76.7 % |
| Versión 3 | 143 | 93.3 % | 87.8 % (mejora) | 15.9 % | 80.7 % | 79.3 % (mejora) |

Nota: cada versión se compara con la anterior. Donde no dice “mejora”, no hubo una diferencia clara. En la columna de las marcadas por error, lo mejor es que baje. En la versión 3, la mejora del valor predictivo positivo está cerca del límite: su intervalo va de 0.1 a 5.1 puntos.

Fuente: elaboración propia a partir de la pestaña “Aprendizaje”. Se repite con sus botones si se parte del modelo inicial, sin historias de la demostración ya validadas, y si cada tanda se simula y se aprueba en orden.

Cada versión conserva sus ejemplos, su comparación, su huella y el nombre de quien la decidió. Lo que se decide en la página vale solo para la versión que se está mirando. Si después de entrenarla alguien cambia, reabre o borra una de las historias de las que aprendió, la página lo avisa. Hay una excepción: las de la demostración o de práctica que se borran no se cuentan si ya enseñaban a la versión en uso, porque esa versión guarda su copia. Se puede volver al modelo inicial o a una versión que ya estuvo en uso. El botón “Empezar de nuevo” borra todas las versiones y las historias de práctica, y conserva la bitácora. Las historias ya cargadas conservan la probabilidad y la huella del modelo que las procesó. Una versión solo se abre si su huella coincide con la de su ficha y con la que guarda la base. Si no coincide, el sistema no cambia de modelo por su cuenta: una persona elige a cuál volver.

Las agencias reguladoras de los Estados Unidos, Canadá y el Reino Unido publicaron diez principios de buenas prácticas de aprendizaje automático para dispositivos médicos (Food and Drug Administration et al., 2021). Tres se relacionan con este aprendizaje. El principio 4 propone que los datos de entrenamiento sean independientes de los de prueba. Aquí, las 400 historias reservadas no entran al entrenamiento, pero salen de la misma plantilla. El principio 7 pone el foco en el desempeño de la persona y la inteligencia artificial como equipo. Aquí, una persona decide cada versión y, salvo en la simulación, cada evento, pero las medidas evalúan solo al modelo. El principio 10 dice “Deployed models are monitored for performance and retraining risks are managed”. Aquí, cada versión se compara antes de usarla y se sigue su desempeño con las historias que ya se decidieron. El prototipo es una demostración académica con historias inventadas, y no se afirma que cumpla esos principios.

Este aprendizaje tiene los siguientes límites:

1) La comparación usa siempre las mismas 400 historias. Después de muchas versiones, favorece a la que mejor les calza. En un uso real harían falta casos nuevos en cada comparación.
2) A cada historia la decide una sola persona, y el modelo aprende también de sus errores.
3) El modelo aprende si hubo evento y cuál fue su Id. No usa los eventos del registro detallado del manual de anotación v2.
4) La pantalla muestra también en cuántas historias nuevas coincide cada versión con la persona. La candidata se mide ahí por validación cruzada, y las historias de práctica comparten frases, lo que puede favorecerla.
5) El archivo de cada versión guarda palabras de las historias de las que aprendió, y la base conserva una copia de sus textos. Por ello, no se publican ni se comparten. Esa copia sigue contando si la historia se borra después de cargada, aunque su decisión se hubiera reabierto.
6) El prototipo no es para aprender de historias clínicas reales. Antes harían falta autorización, protección de los datos, revisión por más de una persona y validación clínica.

## Referencias

- Food and Drug Administration, Health Canada y Medicines and Healthcare products Regulatory Agency. (2021, 27 de octubre). *Good machine learning practice for medical device development: guiding principles* (actualizado el 5 de octubre de 2026). GOV.UK. https://www.gov.uk/government/publications/good-machine-learning-practice-for-medical-device-development-guiding-principles/good-machine-learning-practice-for-medical-device-development-guiding-principles
- Pixabay. (2026, 20 de octubre). *Terms of Service*. https://pixabay.com/service/terms/
- Seguro Social de Salud [EsSalud]. (2020). *Directiva de Gerencia General N.° 7-OGCyH-ESSALUD-2020 V.01: Registro, notificación y gestión de los eventos relacionados con la seguridad del paciente en ESSALUD*. Aprobada por la Resolución de Gerencia General N.° 402-GG-ESSALUD-2020, del 4 de marzo de 2020. Primera edición impresa: Lima, marzo de 2021.
