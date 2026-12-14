# -*- coding: utf-8 -*-
"""
Optimizaciones de la inferencia que no cambian el resultado, medidas una historia clínica a la vez.

  texto_compartido  El texto pasa por cuatro vectorizadores TF-IDF: palabras y bigramas del modelo binario, y palabras
                    y bigramas del modelo del Id. de Evento. Cada uno vuelve a pasar a minúsculas, quitar tildes y
                    separar palabras. La variante lo hace una sola vez y entrega a cada vectorizador sus términos ya
                    armados, con el mismo vocabulario y los mismos pesos idf. Se miden tres brazos en orden rotado:
                      original      el pipeline tal como está (ColumnTransformer, FeatureUnion y Pipeline);
                      directo       los mismos vectorizadores llamados uno por uno, sin los contenedores y sin
                                    compartir el texto (separa el efecto de los contenedores);
                      compartido    sin contenedores y con el texto compartido.
                    Se comprueba que las matrices y las probabilidades sean idénticas.
  assume_finite     Omite la revisión de valores infinitos que scikit-learn hace en cada llamada
                    (sklearn.config_context(assume_finite=True)). Por historia se hacen tres llamadas en orden rotado:
                    sin, con y otra vez sin (control de ruido).
  micro_lotes       Comprueba que procesar 128 historias juntas da las mismas probabilidades que una por una.

Uso:  python -m latencia.optimizaciones [--n 500]
"""
import argparse
import copy
import re
import time

import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import strip_accents_unicode

from .comun import SEMILLA, asegurar_modelos, entorno, guardar, largos, preparar_entorno, resumen, textos

CALENTAMIENTO = 30
LOTE = 128


def _con_terminos(vec):
    """Copia del vectorizador ajustado que recibe la lista de términos ya armada (mismo vocabulario y mismo idf)."""
    v = copy.copy(vec)
    v.analyzer = _identidad
    return v


def _identidad(terminos):
    return terminos


def _revisar(vec, ngramas):
    ok = (vec.analyzer == "word" and vec.lowercase and vec.strip_accents == "unicode" and vec.preprocessor is None
          and vec.tokenizer is None and vec.stop_words is None and tuple(vec.ngram_range) == ngramas)
    if not ok:
        raise ValueError(f"El vectorizador no tiene la configuración esperada: {vec}")


class TextoCompartido:
    def __init__(self, det):
        ct = det.pipe.named_steps["atributos"]
        self.clf = det.pipe.named_steps["clf"]
        self.c = ct.named_transformers_["C_dominio"]
        self.cols_c = next(c for n, _, c in ct.transformers_ if n == "C_dominio")
        union = dict(det.anexo02.pipe.named_steps["texto"].transformer_list)
        self.eventos = det.anexo02.pipe.named_steps["eventos"]
        self.orig = {"A": ct.named_transformers_["A_palabras"], "B": ct.named_transformers_["B_bigramas"],
                     "aA": union["A_palabras"], "aB": union["B_bigramas"]}
        for k, v in self.orig.items():
            _revisar(v, (1, 1) if k.endswith("A") else (2, 2))
        self.patron = re.compile(self.orig["A"].token_pattern)
        if any(v.token_pattern != self.orig["A"].token_pattern for v in self.orig.values()):
            raise ValueError("Los vectorizadores no separan las palabras con el mismo patrón.")
        self.v = {k: _con_terminos(v) for k, v in self.orig.items()}

    def terminos(self, texto):
        fichas = self.patron.findall(strip_accents_unicode(texto.lower()))     # mismo orden que scikit-learn
        return fichas, [f"{a} {b}" for a, b in zip(fichas, fichas[1:])]

    def inferir(self, tabla):
        """Brazo compartido: sin contenedores y con el texto separado una sola vez."""
        fichas, bigramas = self.terminos(tabla["text"].iloc[0])
        x = sparse.hstack([self.v["A"].transform([fichas]), self.v["B"].transform([bigramas]),
                           self.c.transform(tabla[self.cols_c])]).tocsr()
        xe = sparse.hstack([self.v["aA"].transform([fichas]), self.v["aB"].transform([bigramas])]).tocsr()
        return x, self.clf.predict_proba(x)[:, 1], self.eventos.predict_proba(xe)

    def inferir_directo(self, tabla):
        """Brazo directo: sin contenedores, pero cada vectorizador vuelve a procesar el texto."""
        texto = [tabla["text"].iloc[0]]
        x = sparse.hstack([self.orig["A"].transform(texto), self.orig["B"].transform(texto),
                           self.c.transform(tabla[self.cols_c])]).tocsr()
        xe = sparse.hstack([self.orig["aA"].transform(texto), self.orig["aB"].transform(texto)]).tocsr()
        return x, self.clf.predict_proba(x)[:, 1], self.eventos.predict_proba(xe)


def _dif(a, b):
    if sparse.issparse(a):
        d = abs(a - b)
        return float(d.max()) if d.nnz else 0.0
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    preparar_entorno()
    modelos = asegurar_modelos()
    from prototipo import contrato, detector, extraccion

    det = detector.cargar()
    cats = det.categorias()
    ct = det.pipe.named_steps["atributos"]
    clf = det.pipe.named_steps["clf"]
    tc = TextoCompartido(det)
    pc = time.perf_counter
    salida = {"entorno": entorno(), "modelos": modelos, "n": args.n, "calentamiento": CALENTAMIENTO, "juegos": {}}

    def original(tabla):
        x = ct.transform(tabla)
        return x, clf.predict_proba(x)[:, 1], det.anexo02.pipe.predict_proba(list(tabla["text"]))

    brazos = {"original": original, "directo": tc.inferir_directo, "compartido": tc.inferir}
    nombres = list(brazos)
    for juego in ("corto", "largo"):
        lista = textos(juego, CALENTAMIENTO + args.n, semilla=SEMILLA + 300)
        tablas, eps = [], []
        for i, t in lista:
            ep, _ = extraccion.completar(contrato.Epicrisis(i, t, {}, [], 10), cats)
            eps.append(ep)
            tablas.append(contrato.a_tabla([ep])[["text"] + contrato.VARIABLES])
        tiempos = {b: [] for b in nombres}
        dif = {b: {"matriz": 0.0, "probabilidad": 0.0, "id_evento": 0.0} for b in ("directo", "compartido")}
        for k, tabla in enumerate(tablas):
            orden = nombres[k % 3:] + nombres[:k % 3]                 # orden rotado en cada historia
            res = {}
            for b in orden:
                a = pc()
                res[b] = brazos[b](tabla)
                if k >= CALENTAMIENTO:
                    tiempos[b].append((pc() - a) * 1000)
            for b in ("directo", "compartido"):
                for j, campo in enumerate(("matriz", "probabilidad", "id_evento")):
                    dif[b][campo] = max(dif[b][campo], _dif(res["original"][j], res[b][j]))
        # assume_finite sobre la detección completa (detector.detectar): sin, con y sin otra vez, en orden rotado
        llamadas = ["sin", "con", "sin_control"]
        af = {c: [] for c in llamadas}
        for k, ep in enumerate(eps):
            for c in llamadas[k % 3:] + llamadas[:k % 3]:
                a = pc()
                if c == "con":
                    with sklearn.config_context(assume_finite=True):
                        detector.detectar(det, [ep])
                else:
                    detector.detectar(det, [ep])
                if k >= CALENTAMIENTO:
                    af[c].append((pc() - a) * 1000)
        # micro-lotes: 128 historias juntas frente a una por una
        lote = pd.concat(tablas[CALENTAMIENTO:CALENTAMIENTO + LOTE], ignore_index=True)
        p_lote = det.pipe.predict_proba(lote)[:, 1]
        e_lote = det.anexo02.pipe.predict_proba(list(lote["text"]))
        p_uno = np.concatenate([det.pipe.predict_proba(t)[:, 1] for t in tablas[CALENTAMIENTO:CALENTAMIENTO + LOTE]])
        e_uno = np.vstack([det.anexo02.pipe.predict_proba(list(t["text"])) for t in tablas[CALENTAMIENTO:CALENTAMIENTO + LOTE]])
        p50 = {b: np.percentile(tiempos[b], 50) for b in nombres}
        salida["juegos"][juego] = {
            "largo_caracteres": largos(lista[CALENTAMIENTO:]),
            "texto_compartido": {
                "original_ms": resumen(tiempos["original"]), "directo_ms": resumen(tiempos["directo"]),
                "compartido_ms": resumen(tiempos["compartido"]),
                "reduccion_p50_pct_compartido_vs_original": round(100 * (1 - p50["compartido"] / p50["original"]), 1),
                "reduccion_p50_pct_directo_vs_original": round(100 * (1 - p50["directo"] / p50["original"]), 1),
                "reduccion_p50_pct_compartido_vs_directo": round(100 * (1 - p50["compartido"] / p50["directo"]), 1),
                "max_dif_vs_original": dif},
            "assume_finite": {"sin_ms": resumen(af["sin"]), "con_ms": resumen(af["con"]),
                              "sin_control_ms": resumen(af["sin_control"])},
            "micro_lotes_igualdad": {"historias": LOTE, "max_dif_probabilidad": _dif(p_lote, p_uno),
                                     "max_dif_id_evento": _dif(e_lote, e_uno)},
        }
        r = salida["juegos"][juego]
        print(juego, "| original, directo, compartido (p50 ms):", [round(p50[b], 2) for b in nombres], "| dif", dif,
              "| assume_finite sin/con/sin:", [r["assume_finite"][f"{c}_ms"]["p50"] for c in llamadas],
              "| lotes", r["micro_lotes_igualdad"], flush=True)
    print("Guardado en", guardar("optimizaciones.json", salida))


if __name__ == "__main__":
    main()
