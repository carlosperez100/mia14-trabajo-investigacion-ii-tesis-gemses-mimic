# -*- coding: utf-8 -*-
"""
Efecto del texto compartido ya llevado al prototipo (prototipo/texto_compartido.py), medido sobre detector.detectar(),
que es lo que llama la aplicación. Cada historia pasa por las dos vías en orden alternado:
  compartido  el detector tal como se carga, con la vía del texto compartido;
  original    el mismo detector sin esa vía (pipeline original).
Antes de medir, cada historia toma del texto las variables que este consigna (prototipo/extraccion.py), como en la
aplicación. Se comprueba que las dos vías den la misma salida, campo por campo, salvo la fecha y hora (las probabilidades
de la salida van redondeadas a 4 decimales). Al final se comparan además, sin redondear, las probabilidades de todas las
historias de cada juego, calculadas en lote por las dos vías.

Uso:  python -m latencia.medir_prototipo [--n 500]
"""
import argparse
import dataclasses
import time

import numpy as np

from .comun import SEMILLA, asegurar_modelos, entorno, guardar, largos, preparar_entorno, resumen, textos

CALENTAMIENTO = 30


def _sin_fecha(dets):
    return [{k: v for k, v in d.como_dict().items() if k != "fecha_hora"} for d in dets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    preparar_entorno()
    modelos = asegurar_modelos()
    from prototipo import contrato, detector, extraccion

    det = detector.cargar()
    if det.texto_compartido is None:
        raise SystemExit("El detector cargado no usa el texto compartido: " + " ".join(det.avisos))
    vias = {"compartido": det, "original": dataclasses.replace(det, texto_compartido=None)}
    cats = det.categorias()
    pc = time.perf_counter
    salida = {"entorno": entorno(), "modelos": modelos, "n": args.n, "calentamiento": CALENTAMIENTO, "juegos": {}}
    for juego in ("corto", "largo"):
        lista = textos(juego, CALENTAMIENTO + args.n, semilla=SEMILLA + 400)
        eps = [extraccion.completar(contrato.Epicrisis(i, t, {}, [], 10), cats)[0] for i, t in lista]
        tiempos = {v: [] for v in vias}
        distintas = 0
        for k, ep in enumerate(eps):
            orden = list(vias) if k % 2 == 0 else list(vias)[::-1]
            res = {}
            for v in orden:
                a = pc()
                res[v] = detector.detectar(vias[v], [ep])
                if k >= CALENTAMIENTO:
                    tiempos[v].append((pc() - a) * 1000)
            if _sin_fecha(res["compartido"][0]) != _sin_fecha(res["original"][0]) or res["compartido"][1] or res["original"][1]:
                distintas += 1
        tabla = contrato.a_tabla(eps)[["text"] + contrato.VARIABLES]
        p, P = det.texto_compartido.inferir(tabla)
        exactas = bool(np.array_equal(p, det.pipe.predict_proba(tabla)[:, 1])
                       and np.array_equal(P, det.anexo02.pipe.predict_proba(list(tabla["text"]))))
        p50 = {v: float(np.percentile(tiempos[v], 50)) for v in vias}
        salida["juegos"][juego] = {
            "largo_caracteres": largos(lista[CALENTAMIENTO:]),
            "original_ms": resumen(tiempos["original"]), "compartido_ms": resumen(tiempos["compartido"]),
            "reduccion_p50_pct": round(100 * (1 - p50["compartido"] / p50["original"]), 1),
            "historias_con_salida_distinta": distintas,
            "probabilidades_sin_redondear_identicas": exactas,
        }
        print(juego, "| p50 original, compartido (ms):", round(p50["original"], 2), round(p50["compartido"], 2),
              "| reducción", salida["juegos"][juego]["reduccion_p50_pct"], "% | salidas distintas:", distintas,
              "| idénticas sin redondear:", exactas, flush=True)
    print("Guardado en", guardar("prototipo_texto_compartido.json", salida))


if __name__ == "__main__":
    main()
