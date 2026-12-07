# Enmienda 9 del prerregistro: siete relecturas guardadas antes de 14 × 24 horas, espera contada en días de calendario y análisis de sensibilidad

- Fecha de registro: 7 de diciembre de 2026.
- Lo que se enmienda: de la Enmienda 5 (*commit* ed35d0f), se precisa el párrafo de la sección 2.1 que empieza “Cada epicrisis se lee de nuevo”, sobre la espera antes de la relectura, y se añade un análisis de sensibilidad de la re-revisión. De esa enmienda se precisa también la sección 2.8, que la Enmienda 6 ya había precisado (*commit* d5dcd14, sección 2.9). La precisión trata del archivo de eventos adicionales de la re-revisión, que no existe. Se precisan, además, los pasajes sobre esa espera que siguen vigentes en la Enmienda 2 (*commit* b40b7ac, sección 2.2), en la Enmienda 3 (*commit* fb899b8, sección 2.4) y en el plan de tesis del 17 de noviembre de 2026 (sección 4.6 y Anexo 8). De la Enmienda 8 (*commit* dc43b22), se precisa un pasaje de la sección 3.
- Resumen estructurado: sección `analisis_enmienda_9` de `config/config.yaml`, en este mismo *commit*.
- Origen: conteo de las relecturas guardadas del 6 de diciembre de 2026, a las 13:54.
- Autor: Carlos Pérez Pérez.

## 1. Estado al registrar la enmienda

1) La primera lectura de las 615 epicrisis terminó el 22 de noviembre de 2026. La re-revisión de las 60 terminó el 6 de diciembre. Todos los casos tienen respuesta guardada.
2) Los resultados de la revisión ciega no se han abierto. Los veredictos no se han unido con la clave de la muestra.
3) El investigador conoce sus veredictos. No conoce el grupo ni el puntaje de cada epicrisis, ni a qué caso de la primera lectura corresponde cada relectura (Enmienda 5, sección 2.1). Puede haber reconocido algunas epicrisis (sección 2.4, numeral 2).
4) No se ha calculado ningún análisis de las Enmiendas 5 a 7. La HE1 se contrastó el 26 de noviembre de 2026, y su resultado se publicó en el *commit* e25b264.
5) Fuera de la aplicación de revisión, no se ha mostrado ningún veredicto. De los archivos de respuestas se mostraron columnas, horas de guardado, conteos de control y huellas.
6) El 7 de diciembre, el programa que verifica el registro (Enmienda 6, sección 2.5) comprobó las 475 epicrisis de la primera lectura leídas con la versión 2 y las 60 relecturas. Todas cumplen. Ese programa no lee la clave.
7) El mismo día se corrió el ensayo del programa del análisis, versión 1.14 (Enmienda 7, sección 2.3, numeral 4). Pasó con la cuenta en días de la sección 2.2. Con la cuenta de la versión 1.11 se habría detenido en siete relecturas. El ensayo lee la clave sin unirla con los veredictos.
8) El investigador declara que nunca ha abierto la clave.
9) El archivo de eventos adicionales de la re-revisión no existe. La aplicación lo crea al guardar su primera fila. Se registra como ausente (sección 2.5).
10) Solo el investigador ha leído las epicrisis de la muestra.

## 2. Cambios

### 2.1 Motivo

La Enmienda 5 dice en la sección 2.1: “Cada epicrisis se lee de nuevo al menos dos semanas después de terminar la primera lectura de su bloque.” Para las 30 primeras relecturas, HE4R-01 a HE4R-30, el plazo corre desde el final de la primera lectura de las 241. Esa lectura terminó el 21 de noviembre de 2026 a las 17:02:02, hora de Lima. Para las 30 añadidas, HE4R-31 a HE4R-60, el plazo corre desde el final de la primera lectura de las 615. Esa lectura terminó el 22 de noviembre de 2026 a las 13:10:29.

Las horas del final de cada bloque salen del ensayo del 7 de diciembre, y las de las relecturas, de los conteos del 6 de diciembre. Todas son horas de guardado, en la hora del equipo, que es la de Lima. Las esperas de esta enmienda se miden hasta esa hora, aunque cada relectura empezó antes de guardarse.

Hasta el 6 de diciembre de 2026, la espera se contó como 14 × 24 horas desde el final de cada bloque, como hacía el programa del análisis hasta su versión 1.11. Con esa cuenta, se indicó al investigador que HE4R-01 a HE4R-30 podían releerse desde el 5 de diciembre a las 17:02, y HE4R-31 a HE4R-60 desde el 6 de diciembre a las 13:10. Según el registro de lo trabajado, la indicación se hizo el 22, el 24 y el 29 de noviembre y el 5 de diciembre de 2026 a las 20:18. Ese registro se conserva en el equipo del investigador y no está en el repositorio.

La re-revisión empezó el 5 de diciembre de 2026. HE4R-01 a HE4R-30 se guardaron entre el 5 de diciembre a las 21:23:38 y el 6 de diciembre a las 11:26:54. Al guardarse, las 30 cumplían también 14 × 24 horas. Aunque la hora se había indicado, la lectura siguió después de HE4R-30. HE4R-31 a HE4R-37 se guardaron el 6 de diciembre entre las 11:29:16 y las 11:45:49. Les faltaban entre 1 hora, 24 minutos y 40 segundos y 1 hora, 41 minutos y 13 segundos para cumplir 14 × 24 horas. La razón no se anotó en ese momento. Al registrar esta enmienda se declara que hubo una confusión de la hora, no del día, porque la lectura se guió por la fecha.

Después de HE4R-37 no se guardó ninguna relectura hasta la tarde. Un conteo de las 13:54 de ese día halló la falla, antes del ensayo. Un conteo de las 17:58 aún mostraba 37 relecturas. HE4R-38 a HE4R-60 se guardaron después de ese conteo y hasta las 19:12:38. Al guardarse, todas cumplían 14 × 24 horas.

Las siete relecturas no se pueden repetir. La versión 2 de la aplicación, con la que se lee la re-revisión, no permite modificar un caso guardado (Enmienda 6, sección 2.2, numeral 9, y sección 2.7). Además, una tercera lectura ya no sería ciega respecto de la segunda.

Lo ocurrido es una desviación en la ejecución de la re-revisión. La falla no la halló el ensayo, sino un conteo, pero con la versión 1.11 el ensayo se habría detenido (sección 1, numeral 7). Por ello se registra por analogía con la regla que la Enmienda 7 fija en la sección 2.3, numeral 4, para las fallas del ensayo: “Si una comprobación falla, la falla y lo que se hace con ella se registran por escrito en el repositorio antes de abrir los resultados.” La regla de 14 × 24 horas la aplicaba el programa y se indicó al investigador, pero el texto registrado no fija la hora de la espera. Es una información que falta, uno de los casos que la Enmienda 7 prevé en la sección 2.5. Se precisa en esta enmienda, antes de abrir los resultados.

### 2.2 Precisión de la espera

Ni la Enmienda 5 ni los demás pasajes vigentes sobre la espera fijan la hora. Esos pasajes son el primer párrafo y el numeral 2 de la sección 2.2 de la Enmienda 2, la sección 2.4 de la Enmienda 3, y la sección 4.6 y el Anexo 8 del plan de tesis del 17 de noviembre de 2026. El primer párrafo de la Enmienda 2 cuenta la espera desde la primera lectura de cada epicrisis, y la Enmienda 5 la cuenta desde el final del bloque.

Se deriva que el texto de la Enmienda 5 admite al menos dos cuentas: 14 × 24 horas desde el instante en que terminó el bloque, o 14 días de calendario. Se precisa que la espera de todos esos pasajes se cuenta en días de calendario, en hora de Lima. Una relectura cumple la espera si se guarda en la fecha en que terminó la primera lectura de su bloque más 14 días, o después. Esa fecha es el 5 de diciembre de 2026 para HE4R-01 a HE4R-30 y el 6 de diciembre para HE4R-31 a HE4R-60. Con esta cuenta, las 60 relecturas cumplen la espera y se usan todas.

La decisión se tomó el 6 de diciembre de 2026, después de guardar las 60 relecturas y sin abrir los resultados. Se eligió la cuenta menos estricta de las dos, conociendo las horas de las siete relecturas. La elección se apoya en tres premisas:

1) La Enmienda 5 (sección 2.1) fija 60 relecturas, con una semiamplitud esperada del IC 95 % del kappa de 0.20 en conjunto y de 0.23 en el segundo estrato.
2) Las siete relecturas no se pueden repetir (sección 2.1 de esta enmienda).
3) La cuenta en días es compatible con el texto registrado.

Con la cuenta en horas quedarían 53 relecturas, sin forma de completar las 60 con las epicrisis que sorteó la Enmienda 5. Con la cuenta en días se conservan las 60. Por ello, el análisis principal sigue siendo el de la Enmienda 5, con las 60 relecturas.

Había otras dos opciones. La primera era tomar las 53 relecturas como análisis principal y las 60 como análisis de sensibilidad. La segunda era sortear siete epicrisis de reemplazo, por ejemplo las siete siguientes del sorteo de la Enmienda 5 (sección 2.1, numeral 2). Las dos cambiarían lo que fija la Enmienda 5 en la sección 2.1. La primera cambiaría su análisis principal. La segunda cambiaría sus 60 epicrisis, porque esa sección no prevé sustituir epicrisis sorteadas. Además, las relecturas de reemplazo se harían conociendo ya la desviación.

La Enmienda 7 (sección 2.5) advierte que un cambio elegido cuando ya se conocen los veredictos podría estar influido por ellos. Por ello se registra también el análisis sin las siete relecturas, que muestra si cambian el resultado (sección 2.3).

La espera más corta que admite la cuenta en días es de 13 días, 6 horas, 57 minutos y 58 segundos en el primer bloque y de 13 días, 10 horas, 49 minutos y 31 segundos en el segundo. Son 318.97 y 322.83 horas, un 5.07 % y un 3.92 % menos que las 336 horas de dos semanas. Las esperas más cortas que hubo fueron de 14 días, 4 horas, 21 minutos y 36 segundos en el primer bloque y de 13 días, 22 horas, 18 minutos y 47 segundos en el segundo. Lo que faltaba a las siete relecturas equivale a entre el 0.42 % y el 0.50 % de las 336 horas.

El programa del análisis toma como final de cada bloque la hora de guardado más tardía de su primera lectura. Se deriva que ninguna epicrisis del bloque se guardó por primera vez después de ese momento. Por ello, el intervalo de cada epicrisis desde su propia primera lectura es igual o mayor que el que se cuenta desde el final del bloque. Esto no muestra que cada intervalo llegue a 336 horas. La mediana y el rango de los días entre las dos lecturas se informan en cada estrato, como fija la Enmienda 5 (sección 2.1).

### 2.3 Informe de las siete relecturas y análisis de sensibilidad

Desde su versión 1.12, el programa del análisis informa cuántas relecturas se guardaron el día 14 antes de cumplir 14 × 24 horas. Da sus identificadores y el mínimo y el máximo de las horas que faltaban.

Desde su versión 1.13, el programa calcula también sin esas relecturas las medidas de la re-revisión. Las de la Enmienda 5 (sección 2.1) son el kappa de Cohen de dos categorías con su IC 95 %, el kappa de tres categorías, el porcentaje de acuerdo y la matriz de tres categorías. El programa da además el IC 95 % del kappa de tres categorías, y el acuerdo y la matriz en dos categorías. El cálculo se hace en conjunto y en el segundo estrato, que da la confiabilidad intraevaluador (Enmienda 5, sección 2.1).

Las siete relecturas pertenecen al segundo estrato. Se sortearon entre los casos HE4-242 a HE4-615 (Enmienda 5, sección 2.1, numeral 2), y las 14 epicrisis del primer estrato están entre las 30 primeras (Enmienda 5, sección 2.1). El ensayo del 7 de diciembre comprobó con la clave que HE4R-31 a HE4R-60 vienen de casos posteriores al HE4-241 y que el primer estrato tiene 14 relecturas (sección 1, numeral 7). Sin las siete, el segundo estrato pasa de 46 a 39 relecturas, y el conjunto de 60 a 53.

Este cálculo es un análisis de sensibilidad. No reemplaza al análisis principal, con las 60 relecturas. Los dos se informan juntos. Se comparan de forma descriptiva, sin una prueba de hipótesis. Ninguno interviene en la HE2, cuya referencia es la primera lectura (Enmienda 5, sección 2.1). La diferencia entre los dos se comenta en las limitaciones del informe final. Se sigue así, por analogía, la regla que la Enmienda 3 fija en la sección 2.3 para las partes de su muestra: “Si las partes discrepan, se informa como limitación.”

Desde su versión 1.14, el programa del análisis se detiene mientras esta enmienda no esté registrada, salvo en el ensayo y en las pruebas con datos inventados. Al registrarla, se escribe su *commit* en el programa y después se registra la huella del programa, como fijó la Enmienda 7 para el suyo (sección 2.3, numeral 4).

### 2.4 Limitaciones que se declaran

1) La precisión de la sección 2.2 se decidió después de las dos lecturas, conociendo las horas de las siete relecturas. La regla no usa los veredictos. El investigador conoce sus veredictos de las siete relecturas, pero no a qué epicrisis de la primera lectura corresponde cada una (sección 1, numeral 3).
2) Si se reconoció alguna epicrisis, pudo recordarse su primer veredicto. En ese caso, pudo anticiparse si las siete relecturas suben o bajan el kappa, que es el riesgo que advierte la Enmienda 7 en la sección 2.5.
3) Una espera menor puede favorecer el recuerdo de la primera lectura. Si fue así, el acuerdo de las siete relecturas estaría sobrestimado. El análisis de sensibilidad de la sección 2.3 permite ver su efecto.
4) La aplicación no impidió guardar relecturas antes de la hora indicada. El único control fue un conteo.
5) Las esperas se miden hasta la hora de guardado (sección 2.1). Al empezar su lectura, a cada una de las siete le faltaba más de lo informado. La diferencia es lo que duró esa lectura.
6) El análisis de sensibilidad tiene menos relecturas. Su semiamplitud esperada se calculó con los supuestos de la Enmienda 5 (sección 2.1): un kappa de 0.70, una prevalencia de 0.28 a 0.29 y el error estándar de Cohen (1960). Con esos supuestos, la semiamplitud del IC 95 % del kappa pasa de 0.23 a 0.25 en el segundo estrato y de 0.20 a 0.22 en conjunto.

### 2.5 Pasajes que se precisan

En la Enmienda 5:

1) En la sección 2.1, la espera de dos semanas se cuenta como fija la sección 2.2 de esta enmienda. Las medidas de la re-revisión se informan también como fija la sección 2.3 de esta enmienda.
2) En la sección 2.8, con la precisión de la Enmienda 6 (sección 2.9, numeral 5), el archivo de eventos adicionales de la re-revisión, que no existe (sección 1, numeral 9), se registra como ausente, en lugar de su huella.

En las Enmiendas 2 y 3:

1) En la sección 2.2 de la Enmienda 2, primer párrafo y numeral 2, y en la sección 2.4 de la Enmienda 3, la espera de dos semanas se cuenta como fija la sección 2.2 de esta enmienda.

En el plan de tesis del 17 de noviembre de 2026:

1) En la sección 4.6 y en el Anexo 8, la espera de dos semanas se cuenta como fija la sección 2.2 de esta enmienda.

En la Enmienda 8:

1) En la sección 3, el protocolo queda formado por el prerregistro del 5 de noviembre de 2026 (*commit* fda6828), las Enmiendas 1 a 9 y el plan de tesis del 17 de noviembre de 2026.

En `config/config.yaml`, la sección `analisis_enmienda_9` precisa la clave `rerevision_intraevaluador.espera` de la sección `analisis_enmienda_5` y añade a esa re-revisión el análisis de sensibilidad. Precisa también la clave `antes_de_abrir` de `congelamiento` de la sección `interfaz_enmienda_6` y la clave `protocolo` de `congelamiento` de la sección `he1_enmienda_8`. Las tres secciones se conservan sin cambios como registro.

## 3. Lo que no cambia

Fuera de lo que declara la sección 2, no cambia nada del prerregistro, de las Enmiendas 1 a 8 ni del plan de tesis. En particular, no cambian las 60 epicrisis de la re-revisión, su orden, sus estratos ni sus medidas principales. Tampoco cambian los criterios ni los umbrales de la HE1 y de la HE2, la muestra, sus pesos, la hipótesis general ni la decisión confirmatoria en la HE2.

Con esta enmienda, el protocolo queda formado por el prerregistro del 5 de noviembre de 2026 (*commit* fda6828), las Enmiendas 1 a 9 y el plan de tesis del 17 de noviembre de 2026. Todo cambio posterior sigue la regla de la sección 2.5 de la Enmienda 7.

## Referencia

Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46. https://doi.org/10.1177/001316446002000104
