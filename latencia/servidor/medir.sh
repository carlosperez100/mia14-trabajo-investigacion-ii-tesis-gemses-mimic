#!/bin/sh
# Mediciones en el servidor de demostración (ver latencia/README.md, sección “Medición en el servidor”). Corre dentro de
# un contenedor aparte, con la copia del repositorio montada en /trabajo y los modelos publicados en latencia/_modelos.
# El servidor es compartido y tiene 2 núcleos: la prueba de carga usa un proceso y escalones de 5 a 25 peticiones por
# segundo, y entre repeticiones se espera 60 s.
set -e
python -m latencia.medir_etapas --n 500
python -m latencia.medir_prototipo --n 500
python -m latencia.medir_arranque --procesos 10
for i in 1 2 3; do
  python -m latencia.carga --workers 1 --escalones 5 10 15 20 25 --salida "carga_rep$i.json"
  if [ "$i" -lt 3 ]; then sleep 60; fi
done
python -m latencia.resumen_carga
