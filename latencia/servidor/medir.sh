#!/bin/sh
# Mediciones en el servidor de demostración (ver latencia/README.md, sección “Medición en el servidor”, con los comandos
# docker build y docker run). Corre dentro de un contenedor aparte, con la copia del repositorio montada y los modelos
# publicados en latencia/_modelos.
# El servidor es compartido y tiene 2 núcleos: la prueba de carga usa un proceso y escalones de 5 a 25 peticiones por
# segundo, y entre repeticiones se espera 60 s.
# Los resultados van a latencia/resultados/servidor/, una carpeta nueva, para no tocar los del informe.
set -e
cd "$(dirname "$0")/../.."
export LATENCIA_RESULTADOS=latencia/resultados/servidor
R="$LATENCIA_RESULTADOS"
mkdir -p "$R"
python -m latencia.medir_etapas --n 500
python -m latencia.medir_prototipo --n 500
python -m latencia.medir_arranque --procesos 10
for i in 1 2 3; do
  python -m latencia.carga --workers 1 --escalones 5 10 15 20 25 --salida "carga_rep$i.json" > "$R/carga_rep$i.log" 2>&1 \
    || { tail -n 20 "$R/carga_rep$i.log"; exit 1; }
  tail -n 2 "$R/carga_rep$i.log"
  if [ "$i" -lt 3 ]; then sleep 60; fi
done
python -m latencia.resumen_carga
