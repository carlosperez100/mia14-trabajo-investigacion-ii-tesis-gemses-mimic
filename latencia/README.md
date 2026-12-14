# Mediciones de latencia del detector

Scripts del informe de latencia de la semana 15 (`entregables/semana15/Informe_latencia_CarlosPerez.md`). Miden el prototipo
de la carpeta `prototipo/` con el modelo de demostración y con historias clínicas inventadas. No usan ningún texto de MIMIC-IV.

## Requisitos

Los del prototipo (`prototipo/requirements.txt`), más `fastapi`, `uvicorn`, `aiohttp`, `psutil` y `matplotlib` para el servicio
mínimo, la prueba de carga y las figuras. La medición del 14-12-2026 usó Python 3.13.9 (Anaconda), FastAPI 0.141.1, uvicorn 0.52.1,
aiohttp 3.13.2 y psutil 7.0.0.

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

## Archivos

| Archivo | Qué hace |
|---|---|
| `comun.py` | Variables de entorno del contenedor, entrenamiento de los modelos, juegos de textos corto y largo, percentiles (también censurados) |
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
