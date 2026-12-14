# Imagen solo para medir en el servidor: la del prototipo publicado más el servicio mínimo, el cliente de la prueba de
# carga y git (para que los resultados anoten el commit). Mismas versiones que la medición del informe. No se despliega.
FROM mia14-prototipo:latest
USER root
RUN apt-get update && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir fastapi==0.141.1 uvicorn==0.52.1 aiohttp==3.13.2 psutil==7.0.0
