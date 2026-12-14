# -*- coding: utf-8 -*-
"""
Micro-lotes: tiempo por lote y por historia clínica según el tamaño del lote (1, 8, 16, 32, 64 y 128), con el juego
largo. Cada repetición toma al azar las historias del lote, toma las variables del texto de cada una y llama una vez a
detector.detectar con todo el lote, como la carga por lote del prototipo (sin guardar en la base).

Uso:  python -m latencia.medir_lotes [--repeticiones 30]
"""
import argparse
import time

import numpy as np

from .comun import SEMILLA, asegurar_modelos, entorno, guardar, largos, preparar_entorno, resumen, textos

TAMANOS = [1, 8, 16, 32, 64, 128]
CALENTAMIENTO = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeticiones", type=int, default=30)
    args = ap.parse_args()
    preparar_entorno()
    modelos = asegurar_modelos()
    from prototipo import contrato, detector, extraccion

    det = detector.cargar()
    cats = det.categorias()
    lista = textos("largo", 600, semilla=SEMILLA + 100)
    rng = np.random.default_rng(SEMILLA)
    salida = {"entorno": entorno(), "modelos": modelos, "juego": "largo", "largo_caracteres": largos(lista),
              "repeticiones": args.repeticiones, "calentamiento": CALENTAMIENTO, "tamanos": {}}
    for tam in TAMANOS:
        por_lote, por_historia = [], []
        for r in range(CALENTAMIENTO + args.repeticiones):
            elegidas = rng.choice(len(lista), size=tam, replace=False)
            eps = [contrato.Epicrisis(f"{lista[j][0]}-{r}", lista[j][1], {}, ["I10", "E11.9"], 10) for j in elegidas]
            a = time.perf_counter()
            eps = [extraccion.completar(ep, cats)[0] for ep in eps]
            dets, errores = detector.detectar(det, eps)
            t = (time.perf_counter() - a) * 1000
            if errores or len(dets) != tam:
                raise RuntimeError(f"lote de {tam}: {errores}")
            if r >= CALENTAMIENTO:
                por_lote.append(t)
                por_historia.append(t / tam)
        salida["tamanos"][str(tam)] = {"lote_ms": resumen(por_lote), "por_historia_ms": resumen(por_historia),
                                       "historias_por_segundo_p50": round(1000 / float(np.percentile(por_historia, 50)), 1)}
        print(tam, salida["tamanos"][str(tam)]["por_historia_ms"]["p50"], "ms por historia;",
              salida["tamanos"][str(tam)]["lote_ms"]["p95"], "ms p95 del lote", flush=True)
    print("Guardado en", guardar("lotes.json", salida))


if __name__ == "__main__":
    main()
