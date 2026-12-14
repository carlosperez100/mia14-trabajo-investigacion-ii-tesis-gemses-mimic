# -*- coding: utf-8 -*-
"""
Tiempo por etapa de una historia clínica procesada sola, como en la pantalla “Detectar” del prototipo.

Dos pasadas sobre los mismos textos de cada juego (corto y largo):
  etapas  cronometra cada etapa por separado (variables del texto, contrato, tabla, bloques A, B y C, clasificador,
          propuesta del Id. de Evento, códigos CIE, apertura de la base y guardado);
  total   cronometra la secuencia real de la aplicación de punta a punta: extraccion.completar, detector.detectar y
          almacen.guardar_lote dentro de almacen.conexion.
Las primeras CALENTAMIENTO historias de cada juego no se cuentan.

Uso:  python -m latencia.medir_etapas [--n 500]
"""
import argparse
import time

import numpy as np
from scipy import sparse

from .comun import (MODELOS, asegurar_modelos, entorno, guardar, largos, preparar_entorno, resumen, textos)

CALENTAMIENTO = 30
CODIGOS = ["I10", "E11.9"]
ETAPAS = ["variables_del_texto", "contrato", "tabla", "bloque_A_palabras", "bloque_B_bigramas", "bloque_C_dominio",
          "clasificador", "id_evento_anexo02", "codigos_cie", "abrir_base", "guardar"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    preparar_entorno()
    modelos = asegurar_modelos()
    from prototipo import almacen, codigos, contrato, detector, extraccion

    t0 = time.perf_counter()
    det = detector.cargar()
    carga_ms = (time.perf_counter() - t0) * 1000
    ct = det.pipe.named_steps["atributos"]
    clf = det.pipe.named_steps["clf"]
    cols_c = next(c for nombre, _, c in ct.transformers_ if nombre == "C_dominio")
    cats = det.categorias()
    pc = time.perf_counter

    salida = {"entorno": entorno(), "modelos": modelos, "carga_modelo_ms": round(carga_ms, 1), "n": args.n,
              "calentamiento": CALENTAMIENTO, "juegos": {}}
    for juego in ("corto", "largo"):
        lista = textos(juego, CALENTAMIENTO + args.n)
        base = MODELOS / f"medicion_{juego}.sqlite"
        for sufijo in ("", "-journal", "-wal", "-shm"):
            base.with_name(base.name + sufijo).unlink(missing_ok=True)

        # Pasada 1: etapas
        tiempos = {e: [] for e in ETAPAS}
        iguales = True
        for k, (id_, texto) in enumerate(lista):
            r = {}
            ep = contrato.Epicrisis(f"E{id_}", texto, {}, list(CODIGOS), 10)
            a = pc(); ep, _ = extraccion.completar(ep, cats); r["variables_del_texto"] = pc() - a
            a = pc(); errores = contrato.validar(ep); r["contrato"] = pc() - a
            if errores:
                raise RuntimeError(f"{id_}: {errores}")
            a = pc(); tabla = contrato.a_tabla([ep])[["text"] + contrato.VARIABLES]; r["tabla"] = pc() - a
            a = pc(); xa = ct.named_transformers_["A_palabras"].transform(tabla["text"]); r["bloque_A_palabras"] = pc() - a
            a = pc(); xb = ct.named_transformers_["B_bigramas"].transform(tabla["text"]); r["bloque_B_bigramas"] = pc() - a
            a = pc(); xc = ct.named_transformers_["C_dominio"].transform(tabla[cols_c]); r["bloque_C_dominio"] = pc() - a
            x = sparse.hstack([xa, xb, xc]).tocsr()
            a = pc(); prob = clf.predict_proba(x)[:, 1]; r["clasificador"] = pc() - a
            a = pc(); det.anexo02.proponer([ep.texto]); r["id_evento_anexo02"] = pc() - a
            a = pc(); codigos.revisar(ep.codigos_cie, ep.version_cie); r["codigos_cie"] = pc() - a
            if k == 0 or k == len(lista) - 1:      # la matriz armada por bloques es la misma que arma el pipeline
                iguales &= bool(np.allclose(prob, det.probabilidades(contrato.a_tabla([ep]))))
            dets, _ = detector.detectar(det, [ep])
            a = pc()
            with almacen.conexion(base) as con:
                r["abrir_base"] = pc() - a
                b = pc(); almacen.guardar_lote(con, [ep], dets, "lote", reemplazar=True)
            r["guardar"] = pc() - b                # incluye el commit y el cierre de la conexión
            if k >= CALENTAMIENTO:
                for e in ETAPAS:
                    tiempos[e].append(r[e] * 1000)

        # Pasada 2: secuencia real de punta a punta
        total, solo_deteccion = [], []
        for k, (id_, texto) in enumerate(lista):
            ep = contrato.Epicrisis(f"T{id_}", texto, {}, list(CODIGOS), 10)
            a = pc()
            ep, _ = extraccion.completar(ep, cats)
            b = pc()
            dets, errores = detector.detectar(det, [ep])
            c = pc()
            with almacen.conexion(base) as con:
                almacen.guardar_lote(con, [ep], dets, "lote", reemplazar=True)
            fin = pc()
            if k >= CALENTAMIENTO:
                total.append((fin - a) * 1000)
                solo_deteccion.append((c - b) * 1000)

        medidos = lista[CALENTAMIENTO:]
        salida["juegos"][juego] = {
            "largo_caracteres": largos(medidos),
            "palabras_p50": int(np.percentile([len(t.split()) for _, t in medidos], 50)),
            "etapas_ms": {e: resumen(tiempos[e]) for e in ETAPAS},
            "suma_p50_etapas_ms": round(sum(float(np.percentile(tiempos[e], 50)) for e in ETAPAS), 3),
            "total_ms": resumen(total),
            "solo_deteccion_ms": resumen(solo_deteccion),
            "bloques_iguales_al_pipeline": iguales,
        }
        print(juego, salida["juegos"][juego]["largo_caracteres"], "total p50/p95:",
              salida["juegos"][juego]["total_ms"]["p50"], salida["juegos"][juego]["total_ms"]["p95"], flush=True)
    print("Guardado en", guardar("etapas.json", salida))


if __name__ == "__main__":
    main()
