# -*- coding: utf-8 -*-
"""
TEXTO COMPARTIDO: el texto de cada epicrisis se separa en palabras una sola vez.

Con el modelo de demostración, el texto pasa por cuatro vectorizadores TF-IDF: palabras y bigramas del modelo de
detección, y palabras y bigramas del modelo del Id. de Evento. Cada uno vuelve a pasar el texto a minúsculas, quitar las
tildes y separar las palabras. Esta vía lo hace una vez por historia, y cada vectorizador recibe sus términos ya armados,
con su mismo vocabulario y sus mismos pesos idf. Además, los vectorizadores se llaman uno por uno, sin los contenedores de
scikit-learn (ColumnTransformer, FeatureUnion y Pipeline). El informe de latencia de la semana 15 midió este cambio y
comprobó que las matrices y las probabilidades no cambian (latencia/optimizaciones.py).

La vía solo se usa si el modelo tiene la estructura que aquí se reproduce. Al cargar el modelo, se comparan las dos vías
con textos armados con el vocabulario del propio modelo. Si las probabilidades no son idénticas, se usa el pipeline
original y se avisa. tests/test_texto_compartido.py hace la misma comparación con historias de demostración.
"""
import copy
import re

import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, strip_accents_unicode
from sklearn.pipeline import FeatureUnion, Pipeline

from . import contrato

COLUMNA_TEXTO = "text"
NGRAMAS = ((1, 1), (2, 2))          # palabras y bigramas: lo que usan los bloques A y B (src/features.py)
VECTORIZADORES = (CountVectorizer, TfidfVectorizer)   # tipos exactos: una subclase podría separar el texto de otro modo
TERMINOS_PRUEBA = 300               # términos de cada vocabulario con que se arma el texto de la comprobación


class NoAplica(Exception):
    """El modelo no tiene la estructura que esta vía reproduce: el detector usa el pipeline original."""


def _identidad(terminos):
    return terminos


def _revisar(vec):
    """Rango de n-gramas del vectorizador, si separa el texto como lo reproduce esta vía."""
    if type(vec) not in VECTORIZADORES:
        raise NoAplica("El bloque de texto no es un vectorizador de conteo o TF-IDF de scikit-learn.")
    if not (vec.analyzer == "word" and vec.input == "content" and vec.lowercase and vec.strip_accents == "unicode"
            and vec.preprocessor is None and vec.tokenizer is None and vec.stop_words is None
            and tuple(vec.ngram_range) in NGRAMAS and hasattr(vec, "vocabulary_")):
        raise NoAplica("El vectorizador no separa el texto como lo reproduce esta vía.")
    return tuple(vec.ngram_range)


def _con_terminos(vec):
    """Copia del vectorizador ajustado que recibe los términos ya armados, con el mismo vocabulario y el mismo idf."""
    v = copy.copy(vec)
    v.analyzer = _identidad
    return v


class TextoCompartido:
    def __init__(self, pipe, pipe_eventos=None):
        if type(pipe) is not Pipeline or [n for n, _ in pipe.steps] != ["atributos", "clf"]:
            raise NoAplica("El modelo de detección no tiene los pasos “atributos” y “clf”.")
        ct = pipe.named_steps["atributos"]
        if type(ct) is not ColumnTransformer or ct.transformer_weights or not getattr(ct, "sparse_output_", False):
            raise NoAplica("Los atributos no salen de un ColumnTransformer disperso y sin pesos.")
        self.clf = pipe.named_steps["clf"]
        vectorizadores = []
        self.bloques = []                                    # en el orden de ColumnTransformer
        for _, trans, cols in ct.transformers_:
            if isinstance(trans, str):
                if trans == "drop":
                    continue
                raise NoAplica("El modelo pasa columnas sin transformar.")
            if isinstance(trans, CountVectorizer):              # _revisar() exige además el tipo exacto
                if cols != COLUMNA_TEXTO:
                    raise NoAplica("Un vectorizador no lee la columna del texto.")
                self.bloques.append(("texto", _con_terminos(trans), _revisar(trans)))
                vectorizadores.append(trans)
            else:
                self.bloques.append(("tabla", trans, cols))
        if not vectorizadores:
            raise NoAplica("El modelo no tiene bloques de texto.")
        self.eventos, self.bloques_eventos = None, []
        if pipe_eventos is not None:
            if type(pipe_eventos) is not Pipeline or [n for n, _ in pipe_eventos.steps] != ["texto", "eventos"]:
                raise NoAplica("El modelo del Id. de Evento no tiene los pasos “texto” y “eventos”.")
            union = pipe_eventos.named_steps["texto"]
            if type(union) is not FeatureUnion or union.transformer_weights:
                raise NoAplica("El texto del modelo del Id. de Evento no sale de una FeatureUnion sin pesos.")
            for _, trans in union.transformer_list:
                self.bloques_eventos.append((_con_terminos(trans), _revisar(trans)))
                vectorizadores.append(trans)
            self.eventos = pipe_eventos.named_steps["eventos"]
        patrones = {v.token_pattern for v in vectorizadores}
        if len(patrones) != 1:
            raise NoAplica("Los vectorizadores no separan las palabras con el mismo patrón.")
        self.patron = re.compile(patrones.pop())
        if self.patron.groups > 1:
            raise NoAplica("El patrón de palabras tiene más de un grupo de captura.")
        self.vectorizadores = vectorizadores                 # los originales, para armar el texto de la comprobación

    def terminos(self, texto):
        """Palabras y bigramas en el mismo orden en que los arma scikit-learn: minúsculas, sin tildes y separadas."""
        palabras = self.patron.findall(strip_accents_unicode(texto.lower()))
        return {(1, 1): palabras, (2, 2): [f"{a} {b}" for a, b in zip(palabras, palabras[1:])]}

    def inferir(self, tabla):
        """Probabilidad de evento por historia y, si hay modelo del Id. de Evento, su matriz de probabilidades."""
        terminos = [self.terminos(t) for t in tabla[COLUMNA_TEXTO]]
        partes = [obj.transform([t[extra] for t in terminos]) if tipo == "texto" else obj.transform(tabla[extra])
                  for tipo, obj, extra in self.bloques]
        p = self.clf.predict_proba(sparse.hstack(partes).tocsr())[:, 1]
        if self.eventos is None:
            return p, None
        xe = sparse.hstack([v.transform([t[ng] for t in terminos]) for v, ng in self.bloques_eventos]).tocsr()
        return p, self.eventos.predict_proba(xe)

    def tabla_de_prueba(self):
        """Dos historias armadas con términos de los vocabularios del modelo, una de ellas en mayúsculas y con tildes."""
        palabras = []
        for v in self.vectorizadores:
            vocab = sorted(v.vocabulary_, key=v.vocabulary_.get)
            for termino in vocab[::max(1, len(vocab) // TERMINOS_PRUEBA)]:
                palabras.extend(termino.split(" "))
        texto = " ".join(palabras)
        variante = "Comprobación: ÁÉÍÓÚ, Ñandú; 12.5 mg/día. " + " ".join(p.upper() for p in palabras[::-1])
        return contrato.a_tabla([contrato.Epicrisis("comprobacion-1", texto),
                                 contrato.Epicrisis("comprobacion-2", variante, {"edad": 70, "uci": 1})])


def preparar(pipe, pipe_eventos=None):
    """Devuelve (vía, aviso). La vía es None si el modelo no tiene la estructura esperada (sin aviso) o si, al
    comprobarla, sus probabilidades no son idénticas a las del pipeline original (con aviso)."""
    try:
        via = TextoCompartido(pipe, pipe_eventos)
    except NoAplica:
        return None, None
    except Exception as e:                                   # noqa: BLE001 — cualquier otra falla deja el pipeline original
        return None, f"No se pudo armar la vía rápida del texto ({type(e).__name__}): se usa el pipeline original."
    try:
        tabla = via.tabla_de_prueba()[[COLUMNA_TEXTO] + contrato.VARIABLES]
        p, P = via.inferir(tabla)
        iguales = np.array_equal(p, pipe.predict_proba(tabla)[:, 1])
        if pipe_eventos is not None:
            iguales = iguales and np.array_equal(P, pipe_eventos.predict_proba(list(tabla[COLUMNA_TEXTO])))
    except Exception as e:                                   # noqa: BLE001 — cualquier falla deja el pipeline original
        return None, f"No se pudo comprobar la vía rápida del texto ({type(e).__name__}): se usa el pipeline original."
    if not iguales:
        return None, "La vía rápida del texto no dio las mismas probabilidades que el pipeline original: se usa el original."
    return via, None
