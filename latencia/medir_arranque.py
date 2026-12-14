# -*- coding: utf-8 -*-
"""
Arranque en frío y precarga: en procesos nuevos (10 por defecto) se mide el tiempo de importar el prototipo, el de
abrir el modelo (detector.cargar, que verifica las huellas y abre también el modelo del Id. de Evento), la memoria
del proceso después de cada paso y el tiempo de las primeras detecciones frente a las siguientes.

Uso:  python -m latencia.medir_arranque [--procesos 10]
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from .comun import RAIZ, asegurar_modelos, entorno, guardar, preparar_entorno, resumen

HIJO = r"""
import json, os, sys, time
t0 = time.perf_counter()
import psutil
proc = psutil.Process()
sys.path.insert(0, sys.argv[1])
from latencia.comun import preparar_entorno, textos
preparar_entorno()
rss0 = proc.memory_info().rss
a = time.perf_counter()
from prototipo import contrato, detector, extraccion
importar = time.perf_counter() - a
rss1 = proc.memory_info().rss
lista = textos("largo", 26, semilla=7)
a = time.perf_counter()
det = detector.cargar()
cargar = time.perf_counter() - a
rss2 = proc.memory_info().rss
cats = det.categorias()
tiempos = []
for i, t in lista:
    a = time.perf_counter()
    ep, _ = extraccion.completar(contrato.Epicrisis(i, t, {}, [], 10), cats)
    detector.detectar(det, [ep])
    tiempos.append((time.perf_counter() - a) * 1000)
mi = proc.memory_info()
print(json.dumps({"importar_ms": importar * 1000, "cargar_ms": cargar * 1000, "rss_inicio_mb": rss0 / 2**20,
                  "rss_importado_mb": rss1 / 2**20, "rss_modelo_mb": rss2 / 2**20, "rss_final_mb": mi.rss / 2**20,
                  "pico_mb": getattr(mi, "peak_wset", mi.rss) / 2**20, "deteccion_ms": tiempos}))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=10)
    args = ap.parse_args()
    preparar_entorno()
    modelos = asegurar_modelos()
    corridas = []
    for _ in range(args.procesos):
        r = subprocess.run([sys.executable, "-c", HIJO, str(RAIZ)], capture_output=True, text=True, timeout=300)
        linea = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if r.returncode or not linea:
            raise RuntimeError(r.stderr[-2000:])
        corridas.append(json.loads(linea[-1]))
    det = np.array([c["deteccion_ms"] for c in corridas])
    salida = {
        "entorno": entorno(), "modelos": modelos, "procesos": args.procesos,
        "importar_ms": resumen([c["importar_ms"] for c in corridas]),
        "cargar_modelo_ms": resumen([c["cargar_ms"] for c in corridas]),
        "memoria_mb": {k: resumen([c[k] for c in corridas]) for k in
                       ("rss_inicio_mb", "rss_importado_mb", "rss_modelo_mb", "rss_final_mb", "pico_mb")},
        "primera_deteccion_ms": resumen(det[:, 0]), "segunda_deteccion_ms": resumen(det[:, 1]),
        "deteccion_6_a_26_ms": resumen(det[:, 5:].ravel()),
    }
    print(json.dumps({k: salida[k] for k in ("importar_ms", "cargar_modelo_ms", "primera_deteccion_ms",
                                             "segunda_deteccion_ms", "deteccion_6_a_26_ms")}, indent=1))
    print({k: v["p50"] for k, v in salida["memoria_mb"].items()})
    print("Guardado en", guardar("arranque.json", salida))


if __name__ == "__main__":
    main()
