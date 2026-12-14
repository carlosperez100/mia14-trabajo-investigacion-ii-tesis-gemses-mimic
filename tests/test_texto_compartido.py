# -*- coding: utf-8 -*-
"""La vía del texto compartido (prototipo/texto_compartido.py) da exactamente las mismas probabilidades que el pipeline
original, con y sin el modelo del Id. de Evento, y si no puede garantizarlo el detector vuelve al original."""
import copy
import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest

from prototipo import anexo02_texto, contrato, detector, modelo_demo, rutas, texto_compartido
from prototipo.entrenar_local import entrenar


@pytest.fixture(scope="module")
def entrenados(tmp_path_factory):
    d = modelo_demo.generar_epicrisis(n=240, semilla=13)
    ruta = tmp_path_factory.mktemp("modelo") / "modelo_demo.joblib"
    ficha = entrenar(d.drop(columns=["y", "id_ev"]), d.y.values, ruta, "demostracion", {"datos": "prueba"}, idioma="español")
    anexo02_texto.entrenar(d.text, d.id_ev, anexo02_texto.ruta_companero(ruta), ficha["sha256"], idioma="español")
    return ruta, ficha["sha256"]


@pytest.fixture
def det(entrenados):
    """Detector con el modelo de demostración y su modelo del Id. de Evento, en la carpeta de datos de la prueba."""
    ruta, _ = entrenados
    destino = rutas.ruta_modelo_demo()
    destino.parent.mkdir(parents=True, exist_ok=True)
    for a, b in ((ruta, destino), (anexo02_texto.ruta_companero(ruta), anexo02_texto.ruta_companero(destino))):
        shutil.copy(a, b)
        shutil.copy(a.with_suffix(".ficha.json"), b.with_suffix(".ficha.json"))
    return detector.cargar()


def _historias():
    d = modelo_demo.generar_epicrisis(n=80, semilla=31)
    eps = [contrato.Epicrisis(f"P-{i}", f["text"], {k: f[k] for k in contrato.VARIABLES if pd.notna(f[k])})
           for i, f in enumerate(d.to_dict("records"))]
    base = d.text.iloc[0]
    casos = {
        "mayusculas": base.upper(),
        "puntuacion": base.replace(" ", ";, ").replace("ó", "Ó"),
        "sin_vocabulario": "zzqx " * 40,
        "numeros_y_simbolos": "Dosis 12.5 mg/día; T° 38.4 °C; PA 120/80 mmHg; SpO2 91 %; " * 5,
        "casi_el_maximo": (base + " ") * (contrato.LARGO_MAX // (len(base) + 1)),
    }
    return eps + [contrato.Epicrisis(k, v) for k, v in casos.items()]


def _sin_fecha(dets):
    return [{k: v for k, v in x.como_dict().items() if k != "fecha_hora"} for x in dets]


def test_la_via_se_usa_y_da_lo_mismo_que_el_pipeline(det):
    assert det.texto_compartido is not None and det.anexo02 is not None
    assert not any("vía rápida" in a for a in det.avisos)
    eps = _historias()
    assert all(not contrato.validar(e) for e in eps)
    # probabilidades sin redondear: igualdad exacta
    tabla = contrato.a_tabla(eps)[["text"] + contrato.VARIABLES]
    p, P = det.texto_compartido.inferir(tabla)
    assert np.array_equal(p, det.pipe.predict_proba(tabla)[:, 1])
    assert np.array_equal(P, det.anexo02.pipe.predict_proba(list(tabla["text"])))
    # salida completa del detector, por las dos vías
    rapido, err1 = detector.detectar(det, eps)
    original, err2 = detector.detectar(dataclasses.replace(det, texto_compartido=None), eps)
    assert not err1 and not err2
    assert _sin_fecha(rapido) == _sin_fecha(original)
    assert any(x.marca for x in rapido) and any(x.eventos_anexo02 for x in rapido)   # la prueba ejercita los dos modelos


def test_una_por_una_igual_que_en_lote(det):
    eps = _historias()[:20]
    lote, _ = detector.detectar(det, eps)
    uno = [detector.detectar(det, [e])[0][0] for e in eps]
    assert _sin_fecha(lote) == _sin_fecha(uno)


def test_modelo_sin_id_de_evento(entrenados, tmp_path):
    """Un modelo fuera de la carpeta de demostración se abre sin el modelo del Id. de Evento, como el de la tesis."""
    ruta, huella = entrenados
    otro = tmp_path / "otro.joblib"
    shutil.copy(ruta, otro)
    shutil.copy(ruta.with_suffix(".ficha.json"), otro.with_suffix(".ficha.json"))
    d = detector.cargar(otro, huella)
    assert d.anexo02 is None and d.texto_compartido is not None and d.texto_compartido.eventos is None
    eps = _historias()
    rapido, _ = detector.detectar(d, eps)
    original, _ = detector.detectar(dataclasses.replace(d, texto_compartido=None), eps)
    assert _sin_fecha(rapido) == _sin_fecha(original)
    assert all(x.eventos_anexo02 == [] for x in rapido)


def test_otra_configuracion_usa_el_pipeline_original(det):
    """Si un vectorizador no separa el texto como lo reproduce la vía, no se usa y no hace falta aviso."""
    pipe = copy.deepcopy(det.pipe)
    pipe.named_steps["atributos"].named_transformers_["A_palabras"].strip_accents = None
    assert texto_compartido.preparar(pipe, det.anexo02.pipe) == (None, None)
    pipe = copy.deepcopy(det.pipe)
    pipe.named_steps["atributos"].named_transformers_["B_bigramas"].token_pattern = r"(?u)\b\w+\b"
    assert texto_compartido.preparar(pipe, det.anexo02.pipe) == (None, None)


def test_si_la_comprobacion_falla_avisa_y_usa_el_original(det, monkeypatch):
    original = texto_compartido.TextoCompartido.inferir

    def alterada(self, tabla):
        p, P = original(self, tabla)
        return p + 1e-12, P

    monkeypatch.setattr(texto_compartido.TextoCompartido, "inferir", alterada)
    via, aviso = texto_compartido.preparar(det.pipe, det.anexo02.pipe)
    assert via is None and "mismas probabilidades" in aviso


def test_detectar_usa_la_via_solo_si_cubre_los_modelos_cargados(det, monkeypatch):
    llamadas = []
    original = det.texto_compartido.inferir

    def espia(tabla):
        llamadas.append(len(tabla))
        return original(tabla)

    monkeypatch.setattr(det.texto_compartido, "inferir", espia)
    eps = _historias()[:5]
    detector.detectar(det, eps)
    assert llamadas == [5]                                   # una llamada por lote, con las cinco historias
    # si el detector no tiene modelo del Id. de Evento pero la vía sí, se usa el pipeline original
    sin_id = dataclasses.replace(det, anexo02=None)
    dets, _ = detector.detectar(sin_id, eps)
    assert llamadas == [5] and all(x.eventos_anexo02 == [] for x in dets)


def test_tipos_exactos_y_estructura_del_modelo_del_id(det):
    """Una subclase de TfidfVectorizer podría separar el texto de otro modo: no se usa la vía."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline

    class Otra(TfidfVectorizer):
        pass

    pipe = copy.deepcopy(det.pipe)
    pipe.named_steps["atributos"].named_transformers_["A_palabras"].__class__ = Otra
    assert texto_compartido.preparar(pipe, det.anexo02.pipe) == (None, None)
    otro_id = Pipeline([("union", det.anexo02.pipe.named_steps["texto"]), ("eventos", det.anexo02.pipe.named_steps["eventos"])])
    assert texto_compartido.preparar(det.pipe, otro_id) == (None, None)


def test_una_falla_al_armar_la_via_avisa_y_usa_el_original(det, monkeypatch):
    def falla(self, *a):
        raise RuntimeError("prueba")

    monkeypatch.setattr(texto_compartido.TextoCompartido, "__init__", falla)
    via, aviso = texto_compartido.preparar(det.pipe, det.anexo02.pipe)
    assert via is None and "RuntimeError" in aviso


def test_la_extraccion_no_lee_un_texto_que_pasa_el_maximo():
    from prototipo import extraccion
    base = modelo_demo.generar_epicrisis(n=1, semilla=5).text.iloc[0]
    assert extraccion.completar(contrato.Epicrisis("corto", base))[1]                  # el texto normal sí se lee
    ep = contrato.Epicrisis("largo", (base + " ") * (contrato.LARGO_MAX // len(base) + 1))
    assert len(ep.texto) > contrato.LARGO_MAX
    assert extraccion.completar(ep) == (ep, {})
