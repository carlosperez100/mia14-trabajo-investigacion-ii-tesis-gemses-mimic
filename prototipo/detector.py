# -*- coding: utf-8 -*-
"""
DETECTOR: carga el modelo, verifica su huella y calcula la probabilidad de evento adverso de cada epicrisis.

Orden de carga: el modelo local entrenado con MIMIC-IV (PROTOTIPO_MODELO) y, si no está configurado, el modelo de
demostración (entrenado con epicrisis inventadas). Un .joblib ejecuta código al abrirse, así que el detector solo lo
abre si su SHA-256 coincide con todas las huellas que exige su origen:
  - modelo de demostración de la carpeta local: la huella de su ficha, que se escribe al entrenarlo en esta máquina;
  - modelo local (PROTOTIPO_MODELO): la de su ficha y la fijada en el .env (PROTOTIPO_MODELO_SHA256), sin la cual no
    se abre, porque quien pueda cambiar el modelo también puede cambiar la ficha que está a su lado;
  - versión aprendida del modelo de demostración (prototipo/aprendizaje.py): la de su ficha y la que guarda la base;
  - cualquier otra ruta (por ejemplo, --modelo del lote): la de su ficha y la huella esperada que indica el usuario.
En el servidor de demostración (PROTOTIPO_SERVIDOR=1) solo se abren el modelo de demostración y sus versiones aprendidas.
Con el modelo de demostración se abre además, si está y sus huellas coinciden, el modelo que propone el Id. de Evento
del Anexo N.° 02 (prototipo/anexo02_texto.py). El modelo de la tesis es binario y no lo tiene.
La huella se calcula sobre los mismos bytes que luego se abren, sin volver a leer el archivo.

Si el modelo tiene la estructura esperada, la inferencia separa el texto en palabras una sola vez para todos sus
vectorizadores (prototipo/texto_compartido.py). Esa vía se comprueba al cargar contra el pipeline original y, si no da
probabilidades idénticas, no se usa.

El detector marca y, con el modelo de demostración, propone el Id. de Evento. No muestra términos, coeficientes ni
resaltados del texto, y la decisión de confirmar o no el evento es de una persona.
"""
import hashlib
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import sklearn

from . import anexo02_texto, codigos, contrato, texto_compartido
from .rutas import SRC, dir_versiones, modo_servidor, ruta_modelo_demo, ruta_modelo_local, sha256_esperado

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))          # el pipeline guardado usa las clases de src/features.py


class ErrorModelo(Exception):
    pass


@dataclass
class Detector:
    pipe: object
    sha256: str
    ficha: dict
    ruta: Path
    avisos: list = field(default_factory=list)
    anexo02: object = None          # modelo del Id. de Evento (solo con el de demostración)
    texto_compartido: object = field(default=None, repr=False)   # vía rápida comprobada al cargar, o None

    @property
    def tipo(self):
        return self.ficha.get("tipo", "desconocido")

    @property
    def es_demo(self):
        return self.tipo == "demostracion"

    @property
    def idioma(self):
        """Idioma del texto con que se entrenó: el de su ficha o, si no lo declara, inglés (MIMIC-IV)."""
        return self.ficha.get("idioma", "inglés")

    def probabilidades(self, tabla):
        return self.pipe.predict_proba(tabla[["text"] + contrato.VARIABLES])[:, 1]

    def categorias(self):
        """Categorías que el modelo vio en su entrenamiento, por variable (sin “Sin dato”)."""
        try:
            dom = self.pipe.named_steps["atributos"].named_transformers_["C_dominio"]
            cols = next(t[2] for t in dom.transformers_ if t[0] == "cat")
            enc = dom.named_transformers_["cat"].named_steps["onehotencoder"]
            return {c: [str(x) for x in cats if str(x) != "Sin dato"] for c, cats in zip(cols, enc.categories_)}
        except (AttributeError, KeyError, StopIteration):
            return {}


def ruta_activa():
    return ruta_modelo_local() or ruta_modelo_demo()


def _misma_ruta(a, b):
    """Compara dos rutas ya resueltas, para que la misma ruta escrita de otra forma se reconozca."""
    if a is None or b is None:
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def _leer_ficha(ruta_ficha):
    try:
        ficha = json.loads(ruta_ficha.read_text(encoding="utf-8")) if ruta_ficha.exists() else {}
    except ValueError as e:
        raise ErrorModelo("La ficha del modelo no se puede leer: no se abre.") from e
    return ficha if isinstance(ficha, dict) else {}


def cargar(ruta=None, huella_esperada=None, huella_anexo02=None):
    """Abre el modelo solo si su huella SHA-256 coincide con todas las que exige su origen (ver el docstring del módulo).
    Una versión aprendida se abre con las dos huellas que guarda la base: la del modelo y la del que propone el Id. de Evento."""
    ruta = Path(ruta) if ruta else ruta_activa()
    es_version = _misma_ruta(ruta.parent, dir_versiones())
    if modo_servidor() and not es_version and not _misma_ruta(ruta, ruta_modelo_demo()):
        raise ErrorModelo("En el servidor de demostración solo se abre el modelo de demostración.")
    if not ruta.exists():
        raise ErrorModelo(f"No se encontró el modelo {ruta.name}. Para la demostración, ejecutar: python -m prototipo.modelo_demo")
    datos = ruta.read_bytes()                          # una sola lectura: lo que se verifica es lo que se abre
    huella = hashlib.sha256(datos).hexdigest()
    ficha = _leer_ficha(ruta.with_suffix(".ficha.json"))
    if not ficha.get("sha256"):
        raise ErrorModelo("El modelo no tiene ficha con su huella registrada: no se abre.")
    if (modo_servidor() or es_version) and ficha.get("tipo") != "demostracion":
        raise ErrorModelo("En el servidor de demostración y en las versiones aprendidas solo se abre el modelo de demostración.")
    referencias = [ficha["sha256"]]
    if _misma_ruta(ruta, ruta_modelo_local()):
        if not sha256_esperado():
            raise ErrorModelo("Falta PROTOTIPO_MODELO_SHA256 en el .env: el modelo local solo se abre con su huella fijada.")
        referencias.append(sha256_esperado())
    elif not _misma_ruta(ruta, ruta_modelo_demo()) and not huella_esperada:
        raise ErrorModelo("Un modelo de otra ruta solo se abre si se indica su huella SHA-256 esperada (--sha256).")
    if huella_esperada:
        referencias.append(str(huella_esperada).strip().lower())
    if any(r != huella for r in referencias):
        raise ErrorModelo("La huella SHA-256 del modelo no coincide con la registrada: no se abre.")
    if ficha.get("columnas") and ficha["columnas"] != ["text"] + contrato.VARIABLES:
        raise ErrorModelo("Las columnas del modelo no coinciden con el contrato de entrada.")
    avisos = []
    version = ficha.get("entorno", {}).get("scikit_learn")
    if version and version != sklearn.__version__:
        avisos.append(f"El modelo se entrenó con scikit-learn {version} y el entorno tiene {sklearn.__version__}.")
    try:
        pipe = joblib.load(io.BytesIO(datos))          # joblib usa pickle: solo llega aquí con las huellas verificadas
    except Exception as e:                             # archivo incompleto, o de otra versión de las bibliotecas
        raise ErrorModelo(f"El archivo del modelo no se puede abrir ({type(e).__name__}).") from e
    det = Detector(pipe, huella, ficha, ruta, avisos)
    # El modelo del Id. de Evento solo acompaña al modelo de demostración de su carpeta, que ya se abre con la misma
    # confianza (su ficha), y a una versión aprendida, si se indica la huella que guarda la base. Junto a un modelo local u
    # otro modelo no se abre: su ficha diría lo que quisiera quien la escribió, y la huella fijada en el .env no lo cubre.
    if det.es_demo and (_misma_ruta(ruta, ruta_modelo_demo()) or (es_version and huella_anexo02)):
        try:
            det.anexo02 = anexo02_texto.cargar(anexo02_texto.ruta_companero(ruta), huella, huella_anexo02)
        except anexo02_texto.ErrorAnexo02 as e:
            det.avisos.append(f"{e} El Id. de Evento lo elige quien valida.")
    else:
        det.avisos.append("Este modelo no propone el Id. de Evento del Anexo N.° 02: lo elige quien valida.")
    det.texto_compartido, aviso = texto_compartido.preparar(pipe, det.anexo02.pipe if det.anexo02 else None)
    if aviso:
        det.avisos.append(aviso)
    return det


def detectar(detector, epicrisis):
    """Devuelve (detecciones, errores). Las epicrisis que no cumplen el contrato no se procesan."""
    validas, errores = [], {}
    for i, ep in enumerate(epicrisis):
        e = contrato.validar(ep)
        if e:
            errores[contrato.etiqueta_segura(ep, i)] = e
        else:
            validas.append(ep)
    if not validas:
        return [], errores
    tabla = contrato.a_tabla(validas)
    via = detector.texto_compartido
    if via is not None and (detector.anexo02 is None) == (via.eventos is None):
        p, P = via.inferir(tabla[["text"] + contrato.VARIABLES])
        propuestas = detector.anexo02.propuestas(P) if detector.anexo02 else [[] for _ in validas]
    else:
        p = detector.probabilidades(tabla)
        propuestas = detector.anexo02.proponer([e.texto for e in validas]) if detector.anexo02 else [[] for _ in validas]
    salida = []
    for ep, prob, prop in zip(validas, p, propuestas):
        sin_codigo, anotados = codigos.revisar(ep.codigos_cie, ep.version_cie)
        marca = bool(prob >= contrato.CORTE)
        salida.append(contrato.Deteccion(
            id_epicrisis=ep.id_epicrisis, probabilidad=round(float(prob), 4), marca=marca, sin_codigo=sin_codigo,
            cola=contrato.cola(marca, sin_codigo), codigos_evento=anotados, corte=contrato.CORTE,
            modelo_sha256=detector.sha256, modelo_tipo=detector.tipo, eventos_anexo02=prop if marca else []))
    return salida, errores


def categorias_no_vistas(detector, epicrisis):
    """Avisa de categorías que el modelo no vio: van a la categoría “infrecuente” si el codificador la formó en el
    entrenamiento y, si no, se codifican como ceros (OneHotEncoder con handle_unknown="infrequent_if_exist")."""
    vistas = detector.categorias()
    avisos = []
    for ep in epicrisis:
        for n in contrato.CATEGORICAS:
            v = (ep.variables or {}).get(n)
            if not contrato.vacio(v) and vistas.get(n) and str(v).strip() not in vistas[n]:
                avisos.append(f"{ep.id_epicrisis}: “{v}” en {contrato.ETIQUETAS[n]} no estaba en el entrenamiento.")
    return avisos


def resumen_probabilidades(p):
    p = np.asarray(p, dtype=float)
    return {"n": int(p.size), "marcadas": int((p >= contrato.CORTE).sum())}
