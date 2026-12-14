# -*- coding: utf-8 -*-
"""
Perfil (cProfile) del bloque C, las 18 variables del contexto, en 200 llamadas de una historia clínica larga cada una,
y tiempo de cada sub-bloque (largo de la nota, conteos, numéricas, categóricas y binarias).

Uso:  python -m latencia.perfil_bloque_c   (escribe latencia/resultados/perfil_bloque_c.txt)
"""
import cProfile
import io
import pstats
import time

from .comun import RESULTADOS, asegurar_modelos, preparar_entorno, textos


def main():
    preparar_entorno()
    asegurar_modelos()
    from prototipo import contrato, detector, extraccion

    det = detector.cargar()
    ct = det.pipe.named_steps["atributos"]
    cats = det.categorias()
    cols_c = next(c for n, _, c in ct.transformers_ if n == "C_dominio")
    bloque_c = ct.named_transformers_["C_dominio"]
    tablas = []
    for i, t in textos("largo", 200):
        ep, _ = extraccion.completar(contrato.Epicrisis(i, t, {}, [], 10), cats)
        tablas.append(contrato.a_tabla([ep])[["text"] + contrato.VARIABLES][cols_c])
    for t in tablas[:20]:
        bloque_c.transform(t)
    perfil = cProfile.Profile()
    perfil.enable()
    for t in tablas:
        bloque_c.transform(t)
    perfil.disable()
    s = io.StringIO()
    pstats.Stats(perfil, stream=s).strip_dirs().sort_stats("cumulative").print_stats(20)
    lineas = ["Perfil del bloque C (cProfile, 200 llamadas de una fila; orden por tiempo acumulado).",
              "El perfilador alarga cada llamada; los porcentajes son aproximados.", s.getvalue(),
              "Tiempo medio por llamada de cada sub-bloque, sin perfilador (ms):"]
    for nombre, tr, cols in bloque_c.transformers_:
        if nombre == "remainder":
            continue
        a = time.perf_counter()
        for t in tablas:
            tr.transform(t[cols])
        lineas.append(f"  {nombre}: {(time.perf_counter() - a) / len(tablas) * 1000:.3f}")
    a = time.perf_counter()
    for t in tablas:
        bloque_c.transform(t)
    lineas.append(f"  bloque C completo: {(time.perf_counter() - a) / len(tablas) * 1000:.3f}")
    ruta = RESULTADOS / "perfil_bloque_c.txt"
    ruta.write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas[-7:]))
    print("Guardado en", ruta.relative_to(RESULTADOS.parents[1]))


if __name__ == "__main__":
    main()
