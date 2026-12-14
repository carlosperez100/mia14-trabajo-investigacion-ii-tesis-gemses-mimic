# -*- coding: utf-8 -*-
"""
Comparativo técnico de la línea de base (configuración A: TF-IDF de palabras y regresión logística) frente al modelo
actual (A+B+C), en tiempo de inferencia.

Las dos configuraciones salen de la misma función del proyecto (src/features.pipeline) con los mismos parámetros
(prototipo.entrenar_local.parametros) y se entrenan con las mismas 600 historias inventadas del modelo de demostración.
El modelo A+B+C es el que se abre con detector.cargar (el mismo de las otras mediciones). Para cada historia se mide
pipe.predict_proba de una fila con las dos configuraciones, alternando cuál va primero. La calidad de cada
configuración no se mide aquí: con historias inventadas no tiene sentido, y la del corpus está en
reportes/fe_resultados.json (semana 5).

Uso:  python -m latencia.comparar_baseline [--n 500]
"""
import argparse
import time

import numpy as np

from .comun import SEMILLA, asegurar_modelos, entorno, guardar, largos, preparar_entorno, resumen, textos

CALENTAMIENTO = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    preparar_entorno()
    modelos = asegurar_modelos()
    from prototipo import contrato, detector, entrenar_local, extraccion, modelo_demo
    import features                                   # src/features.py (entrenar_local lo pone en el camino)

    det = detector.cargar()
    cats = det.categorias()
    p, semilla = entrenar_local.parametros()
    d = modelo_demo.generar_epicrisis()
    X = d.drop(columns=["y", "id_ev"])[["text"] + contrato.VARIABLES]
    base = features.pipeline("A", p, semilla).fit(X, d.y.values.astype(int))
    pipes = {"A": base, "A+B+C": det.pipe}
    atributos = {k: int(v.named_steps["clf"].coef_.shape[1]) for k, v in pipes.items()}
    pc = time.perf_counter
    salida = {"entorno": entorno(), "modelos": modelos, "n": args.n, "calentamiento": CALENTAMIENTO,
              "atributos": atributos, "juegos": {}}
    for juego in ("corto", "largo"):
        lista = textos(juego, CALENTAMIENTO + args.n, semilla=SEMILLA + 400)
        tablas = []
        for i, t in lista:
            ep, _ = extraccion.completar(contrato.Epicrisis(i, t, {}, [], 10), cats)
            tablas.append(contrato.a_tabla([ep])[["text"] + contrato.VARIABLES])
        tiempos = {k: [] for k in pipes}
        for k, tabla in enumerate(tablas):
            orden = ["A", "A+B+C"] if k % 2 == 0 else ["A+B+C", "A"]
            for nombre in orden:
                a = pc()
                pipes[nombre].predict_proba(tabla)
                if k >= CALENTAMIENTO:
                    tiempos[nombre].append((pc() - a) * 1000)
        salida["juegos"][juego] = {"largo_caracteres": largos(lista[CALENTAMIENTO:]),
                                   **{f"{k}_ms": resumen(v) for k, v in tiempos.items()}}
        print(juego, {k: (round(float(np.percentile(v, 50)), 2), round(float(np.percentile(v, 95)), 2))
                      for k, v in tiempos.items()}, atributos, flush=True)
    print("Guardado en", guardar("baseline.json", salida))


if __name__ == "__main__":
    main()
