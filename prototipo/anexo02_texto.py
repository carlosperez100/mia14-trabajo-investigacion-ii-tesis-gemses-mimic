# -*- coding: utf-8 -*-
"""
IDENTIFICACIÓN DEL EVENTO: propone el Id. de Evento del Anexo N.° 02 (Directiva N.° 7-OGCyH-ESSALUD-2020) a partir del
texto de la historia clínica.

Solo acompaña al modelo de demostración. El modelo de la tesis es binario (con o sin evento adverso) y no identifica el
evento; este modelo se entrena con las historias clínicas inventadas de prototipo/modelo_demo.py, cuyas frases de evento
llevan el Id. del Anexo N.° 02 que nombra el evento descrito. No tiene validación clínica: la propuesta la confirma o la
descarta una persona en la pestaña “2 · Validar”.

Diseño: los mismos bloques de texto A (palabras) y B (bigramas) de src/features.py, con los parámetros de
config/config.yaml, y una regresión logística por evento (uno contra el resto), con la misma C y class_weight
balanced del modelo binario. Se propone cada evento con probabilidad igual o mayor que el corte de la detección (0.5).

Seguridad: igual que el detector, el .joblib solo se abre si su SHA-256 coincide con su ficha y si la ficha declara
que acompaña al modelo binario cargado (misma huella).
"""
import hashlib
import io
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from . import contrato
from .rutas import SRC

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TIPO = "demostracion_anexo02"
CORTE = contrato.CORTE          # el mismo corte de la detección
MAX_PROPUESTAS = 3


class ErrorAnexo02(Exception):
    pass


def ruta_companero(ruta_modelo):
    """El modelo del Id. de Evento vive junto al modelo binario: modelo_demo.joblib → modelo_demo_anexo02.joblib."""
    ruta_modelo = Path(ruta_modelo)
    return ruta_modelo.with_name(ruta_modelo.stem + "_anexo02.joblib")


def _ids(valor):
    """“601;202” → ["601", "202"]; vacío → []."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return []
    return [x.strip() for x in str(valor).split(";") if x.strip()]


def entrenar(textos, ids_ev, salida, sha_principal, idioma=None):
    """Ajusta el modelo, lo guarda con su ficha y devuelve la ficha. ids_ev: por historia, los Id. separados por “;”."""
    from .entrenar_local import parametros
    import features                                   # src/features.py: los mismos vectorizadores A y B

    p, semilla = parametros()
    etiquetas = [_ids(v) for v in ids_ev]
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(etiquetas)
    if Y.shape[1] == 0:
        raise ErrorAnexo02("No hay ningún Id. de Evento para entrenar.")
    _, vec_a, _ = features.bloque("A", p)
    _, vec_b, _ = features.bloque("B", p)
    pipe = Pipeline([
        ("texto", FeatureUnion([("A_palabras", vec_a), ("B_bigramas", vec_b)])),
        ("eventos", OneVsRestClassifier(LogisticRegression(C=p["logistica"]["C"], class_weight="balanced",
                                                           solver="liblinear", random_state=semilla))),
    ])
    pipe.fit(list(textos), Y)
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipe": pipe, "clases": [int(c) for c in mlb.classes_]}, salida, compress=3)
    ficha = {
        "tipo": TIPO,
        "sha256": hashlib.sha256(salida.read_bytes()).hexdigest(),
        "archivo": salida.name,
        "modelo_principal_sha256": sha_principal,
        "clases": [int(c) for c in mlb.classes_],
        "ejemplos_por_clase": {str(int(c)): int(n) for c, n in zip(mlb.classes_, Y.sum(axis=0))},
        "corte": CORTE,
        "filas": len(etiquetas),
        "configuracion": {"bloques": "A+B", "C": p["logistica"]["C"], "class_weight": "balanced", "semilla": semilla,
                          "estrategia": "una regresión logística por evento (uno contra el resto)"},
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "entorno": {"scikit_learn": sklearn.__version__, "numpy": np.__version__},
    }
    if idioma:
        ficha["idioma"] = idioma
    salida.with_suffix(".ficha.json").write_text(json.dumps(ficha, indent=2, ensure_ascii=False), encoding="utf-8")
    return ficha


@dataclass
class ModeloAnexo02:
    pipe: object
    clases: list
    sha256: str
    ficha: dict

    def proponer(self, textos):
        """Por texto, la lista de {id_ev, probabilidad} con probabilidad ≥ 0.5, de mayor a menor (hasta 3)."""
        if not len(textos):
            return []
        return self.propuestas(self.pipe.predict_proba(list(textos)))

    def propuestas(self, P):
        """Lo mismo que proponer(), a partir de la matriz de probabilidades ya calculada (prototipo/texto_compartido.py)."""
        salida = []
        for fila in np.atleast_2d(P):
            orden = np.argsort(-fila)
            salida.append([{"id_ev": int(self.clases[j]), "probabilidad": round(float(fila[j]), 4)}
                           for j in orden[:MAX_PROPUESTAS] if fila[j] >= CORTE])
        return salida


def cargar(ruta, sha_principal, huella_esperada=None):
    """Abre el modelo del Id. de Evento solo si su huella coincide con su ficha y si acompaña al modelo binario cargado. Con
    huella_esperada (la que guarda la base para una versión aprendida), también debe coincidir con ella."""
    ruta = Path(ruta)
    ruta_ficha = ruta.with_suffix(".ficha.json")
    if not ruta.exists() or not ruta_ficha.exists():
        raise ErrorAnexo02("No está el modelo que propone el Id. de Evento del Anexo N.° 02.")
    try:
        ficha = json.loads(ruta_ficha.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ErrorAnexo02("La ficha del modelo del Id. de Evento no se puede leer: no se abre.") from e
    ficha = ficha if isinstance(ficha, dict) else {}
    datos = ruta.read_bytes()
    huella = hashlib.sha256(datos).hexdigest()
    if ficha.get("tipo") != TIPO or ficha.get("sha256") != huella:
        raise ErrorAnexo02("La huella del modelo del Id. de Evento no coincide con su ficha: no se abre.")
    if huella_esperada and huella != huella_esperada:
        raise ErrorAnexo02("La huella del modelo del Id. de Evento no coincide con la registrada: no se abre.")
    if ficha.get("modelo_principal_sha256") != sha_principal:
        raise ErrorAnexo02("El modelo del Id. de Evento no se entrenó junto con el modelo de detección cargado: no se abre.")
    try:
        obj = joblib.load(io.BytesIO(datos))          # solo llega aquí con las dos huellas verificadas
    except Exception as e:                            # archivo incompleto, o de otra versión de las bibliotecas
        raise ErrorAnexo02(f"El modelo del Id. de Evento no se puede abrir ({type(e).__name__}).") from e
    return ModeloAnexo02(obj["pipe"], obj["clases"], huella, ficha)
