# -*- coding: utf-8 -*-
"""Pruebas del aprendizaje por tandas (aprendizaje.py, practica.py y vista_aprendizaje.py): qué decisiones enseñan, cómo se
compara una versión candidata, quién la aprueba y cómo se vuelve atrás. Solo historias inventadas."""
import hashlib
import json
import re
import shutil
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_score, recall_score
from streamlit.testing.v1 import AppTest

from prototipo import (almacen, anexo02_texto, aprendizaje as ap, contrato, detector, diseno, lote, modelo_demo, practica, revision,
                       rutas, vista_aprendizaje)
from prototipo.entrenar_local import construir_pipeline, entrenar
from prototipo.vistas_ciclo import MOTIVOS_NO

APP = Path(diseno.__file__).with_name("app.py")
SIN = revision.MOTIVOS_SIN_EVENTO
PRAC = almacen.PRACTICA


# ---------------------------------------------------------------- preparación
@pytest.fixture(scope="module")
def etapas(tmp_path_factory):
    """El recorrido se hace una vez y se guarda una copia de cada etapa: con la tanda 1 cargada, con sus decisiones simuladas
    y con la versión candidata entrenada."""
    raiz = tmp_path_factory.mktemp("aprendizaje")
    trabajo = raiz / "trabajo"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PROTOTIPO_DATOS", str(trabajo))
        for nombre in ("PROTOTIPO_MODELO", "PROTOTIPO_MODELO_SHA256", "PROTOTIPO_SERVIDOR"):
            mp.delenv(nombre, raising=False)
        modelo_demo.main()
        shutil.copytree(trabajo, raiz / "inicial")
        carga = ap.cargar_practica()
        shutil.copytree(trabajo, raiz / "cargada")
        simuladas = ap.simular_decisiones()
        shutil.copytree(trabajo, raiz / "decidida")
        assert ap.entrenar_candidata("Prueba") == 1
        shutil.copytree(trabajo, raiz / "candidata")
    return raiz, carga, simuladas


@pytest.fixture
def etapa(etapas, monkeypatch, tmp_path):
    """Pone la prueba en una etapa del recorrido, sobre su propia copia."""
    def ir(nombre):
        destino = tmp_path / f"etapa_{nombre}"
        shutil.copytree(etapas[0] / nombre.removesuffix("_otra"), destino)
        monkeypatch.setenv("PROTOTIPO_DATOS", str(destino))
        return destino
    return ir


def _reescribir(ruta, contenido):
    """Cambia un modelo y pone al día su ficha, como haría quien quiere que no se note. Devuelve la huella nueva."""
    ruta.write_bytes(contenido)
    huella = hashlib.sha256(contenido).hexdigest()
    ficha = json.loads(ruta.with_suffix(".ficha.json").read_text(encoding="utf-8"))
    ruta.with_suffix(".ficha.json").write_text(json.dumps({**ficha, "sha256": huella}), encoding="utf-8")
    return huella


def _historia(con, nombre, filas, origen=PRAC, texto=None):
    """Guarda una historia y decide sus eventos. Cada fila: (Id. propuesto, “sí”, “no” o None, Id. final o motivo)."""
    ep = contrato.Epicrisis(nombre, texto or f"Historia clínica inventada número {nombre}.", {"servicio": "MEDICINA"})
    almacen.guardar_epicrisis(con, ep, origen)
    for id_ev, decision, dato in filas:
        i = con.execute("INSERT INTO identificados (id_epicrisis, id_ev, fuente, creado) VALUES (?, ?, 'texto', '2026-12-23')",
                        (nombre, id_ev)).lastrowid
        if decision == "sí":
            almacen.confirmar(con, i, dato or id_ev, "Hospitalización", "MEDICINA", "2026-12-23", "Prueba")
        elif decision == "no":
            almacen.no_confirmar(con, i, dato, "Prueba", "nota")


# ---------------------------------------------------------------- historias de práctica
def _patron(frase):
    return re.compile(re.sub(r"\\\{\w+\\\}", ".+?", re.escape(frase)))


@pytest.mark.parametrize("juego", practica.JUEGOS)
def test_la_etiqueta_inventada_corresponde_al_texto(juego):
    eventos = [(i, _patron(f)) for i, fs in modelo_demo.EVENTOS for f in fs] + [(i, _patron(f)) for i, f in practica.OTRAS_PALABRAS[juego]]
    previas = [(i, _patron(f)) for i, f in practica.AL_INGRESO[juego]]
    d = practica.historias(200, 5, juego)
    for f in d.itertuples():
        ids = {int(x) for x in f.id_ev.split(";") if x}
        assert ids == {i for i, p in eventos if p.search(f.text)} and f.y == bool(ids)
        assert {i for i, p in previas if p.search(f.text)} == ({f.id_previo} if f.id_previo else set())
        assert f.id_previo not in ids                       # lo que traía al ingreso no es un evento de esta hospitalización
    assert {"ninguna", "otras palabras", "presente al ingreso"} <= set(d.dificultad)


def test_las_historias_reservadas_no_se_parecen_a_las_que_ensenan():
    frases = {j: {f for _, f in practica.AL_INGRESO[j] + practica.OTRAS_PALABRAS[j]} for j in practica.JUEGOS}
    del_modelo = {f for _, fs in modelo_demo.EVENTOS for f in fs}
    assert not frases["tanda"] & frases["comparacion"] and not (frases["tanda"] | frases["comparacion"]) & del_modelo
    ensenan = {ap.huella_texto(t) for t in modelo_demo.generar_epicrisis().text}
    ensenan |= {ap.huella_texto(ep.texto) for k in range(1, 6) for ep, _, _ in practica.tanda(k).values()}
    assert len(ap._huellas_reservadas()) == practica.N_COMPARACION and not ap._huellas_reservadas() & ensenan


def test_una_tanda_se_repite_igual_y_su_numero_sale_del_identificador():
    assert practica.tanda(2) == practica.tanda(2) and practica.tanda(2) != practica.tanda(3)
    assert list(practica.tanda(1))[0] == "PRAC-1001-001" and practica.numero_de("PRAC-1012-007") == 12
    assert practica.numero_de("DEMO-01") is None and practica.numero_de(None) is None


def test_la_tanda_pasa_a_validar_lo_marcado_y_una_muestra_de_lo_no_marcado(etapas, etapa):
    _, carga, _ = etapas
    etapa("cargada")
    with almacen.conexion() as con:
        ide, dets = almacen.identificados(con, practica=True), almacen.detecciones(con, practica=True).set_index("id_epicrisis")
    muestra = ide[ide.fuente == "muestra"]
    assert carga["historias"] == len(dets) == practica.N_TANDA and carga["marcadas"] == dets.marca.sum() and carga["muestra"] == len(muestra) > 0
    assert (dets.loc[muestra.id_epicrisis, "marca"] == 0).all() and muestra.id_ev.isna().all()
    assert set(ide.id_epicrisis) == set(dets[dets.marca == 1].index) | set(muestra.id_epicrisis)
    assert len(muestra) == pytest.approx(ap.PARTE_MUESTRA * ide.id_epicrisis.nunique(), abs=1)


def test_las_historias_de_practica_no_cuentan_ni_crean_un_ersp(etapa):
    etapa("decidida")
    with almacen.conexion() as con:
        assert almacen.detecciones(con).empty and almacen.identificados(con).empty and almacen.eventos(con).empty
        ide = almacen.identificados(con, practica=True)
        assert set(ide.estado) == {"confirmado", "no_confirmado"} and ide.id_evento.isna().all()


def test_borrar_los_datos_de_demostracion_borra_tambien_los_de_practica(etapa):
    etapa("decidida")
    with almacen.conexion() as con:
        almacen.borrar_demo(con)
        assert almacen.detecciones(con, practica=True).empty and ap.decisiones(con).empty


def test_la_simulacion_acierta_y_no_toca_lo_que_decidio_una_persona(etapa):
    etapa("cargada")
    etiquetas = {k: ids for k, (_, ids, _) in practica.tanda(1).items()}
    al_ingreso = {k: previa for k, (_, _, previa) in practica.tanda(1).items()}
    with almacen.conexion() as con:
        ide = almacen.identificados(con, practica=True)
        una = ide[[bool(etiquetas[i]) for i in ide.id_epicrisis]].groupby("id_epicrisis").filter(lambda g: len(g) == 1).iloc[0]
        almacen.no_confirmar(con, int(una.id), SIN["C1"], "Ana")                 # la persona decide lo contrario de la etiqueta
    n = ap.simular_decisiones()
    with almacen.conexion() as con:
        despues = almacen.identificados(con, practica=True).set_index("id")
        d = ap.decisiones(con).set_index("id_epicrisis")
    assert n >= len(ide) - 1 and (despues.estado != "pendiente").all()
    assert despues.loc[una.id, "revisor"] == "Ana" and despues.loc[una.id, "motivo"] == SIN["C1"]
    for f in despues[(despues.estado == "no_confirmado") & (despues.revisor == ap.SIMULACION)].itertuples():
        previa = al_ingreso[f.id_epicrisis]
        assert f.motivo == (SIN["C1"] if previa and (pd.isna(f.id_ev) or f.id_ev == previa) else
                            revision.MOTIVO_OTRO_EVENTO if etiquetas[f.id_epicrisis] else revision.MOTIVO_NINGUN_EVENTO)
    otras = d.drop(index=una.id_epicrisis)
    assert all(f.id_ev == ";".join(str(i) for i in sorted(etiquetas[i_])) for i_, f in otras.iterrows()) and otras.simulada.all()


# ---------------------------------------------------------------- qué decisiones enseñan
CASOS = {
    "confirmado": ([(202, "sí", None)], 1, "202", ""),
    "confirmado con otro Id.": ([(202, "sí", 206)], 1, "206", ""),
    "sin daño": ([(202, "no", SIN["sin_dano"])], 0, "", ""),
    "presente al ingreso": ([(202, "no", SIN["C1"])], 0, "", ""),
    "daño buscado": ([(202, "no", SIN["D3"])], 0, "", ""),
    "ningún evento": ([(202, "no", revision.MOTIVO_NINGUN_EVENTO)], 0, "", ""),
    "otro evento, ya agregado": ([(202, "no", revision.MOTIVO_OTRO_EVENTO), (602, "sí", None)], 1, "602", ""),
    "uno sí y otro no": ([(202, "sí", None), (602, "no", SIN["C1"])], 1, "202", ""),
    "uno sí y otro ya notificado": ([(602, "sí", None), (202, "no", revision.MOTIVO_NOTIFICADO)], 1, "202;602", ""),
    "falta decidir uno": ([(202, "sí", None), (602, None, None)], None, None, "Le falta decidir"),
    "vínculo posible": ([(202, "no", SIN["C2"])], None, None, "Vínculo posible"),
    "vínculo posible y otro no": ([(202, "no", SIN["C2"]), (602, "no", SIN["C1"])], None, None, "Vínculo posible"),
    "ya notificado": ([(202, "no", revision.MOTIVO_NOTIFICADO)], None, None, "Ya estaba notificado"),
    "otro motivo": ([(202, "no", "Otro")], None, None, "Motivo “Otro”"),
    "otro evento, sin agregarlo": ([(202, "no", revision.MOTIVO_OTRO_EVENTO)], None, None, "Falta agregar el evento"),
    "motivo de una base anterior": ([(202, "no", revision.MOTIVO_OTRO_EVENTO_ANTES)], None, None, "Motivo de una versión anterior"),
}


@pytest.mark.parametrize("caso", CASOS)
def test_que_ensena_cada_decision(caso):
    filas, y, ids, excluida = CASOS[caso]
    with almacen.conexion() as con:
        _historia(con, "H-1", filas)
        d, e = ap.decisiones(con), ap.ejemplos(con)
    f = d.iloc[0]
    if excluida:
        assert len(d) == 1 and f.excluida.startswith(excluida) and e.empty
    else:
        assert f.excluida == "" and (f.y, f.id_ev) == (y, ids) and len(e) == 1 and e.nueva.all()


def test_los_motivos_de_la_pantalla_estan_clasificados():
    no_ensenan = set(ap.NO_ENSENAN) - {revision.MOTIVO_OTRO_EVENTO_ANTES}         # ese ya no se ofrece
    assert set(MOTIVOS_NO) == ap.SIN_EVENTO | no_ensenan and not ap.SIN_EVENTO & set(ap.NO_ENSENAN)


def test_un_evento_anulado_en_el_registro_detallado_deja_de_ensenar():
    with almacen.conexion() as con:
        _historia(con, "CARGADA", [(202, "sí", None)], origen="demo")
        assert ap.ejemplos(con).id_epicrisis.tolist() == ["CARGADA"]
        almacen.cambiar_estado(con, int(almacen.eventos(con).id.iloc[0]), "descartado", "Ana")
        assert ap.ejemplos(con).empty and "se anuló después" in ap.decisiones(con).excluida.iloc[0]


def test_lo_pendiente_no_aparece_y_un_texto_repetido_cuenta_una_vez():
    con_reserva = ap._reservadas().text.iloc[0]
    with almacen.conexion() as con:
        assert ap.decisiones(con).empty and ap.ejemplos(con).empty
        _historia(con, "PEND", [(202, None, None)])
        _historia(con, "IGUAL-1", [(202, "sí", None)], texto="El mismo texto.")
        _historia(con, "IGUAL-2", [(202, "sí", None)], texto="El  mismo\ntexto.")            # solo cambian los espacios
        _historia(con, "CONTRA-1", [(202, "sí", None)], texto="Otro texto igual.")
        _historia(con, "CONTRA-2", [(202, "no", SIN["C1"])], texto="Otro texto igual.")
        _historia(con, "RESERVA", [(202, "sí", None)], texto=con_reserva)
        d, e = ap.decisiones(con).set_index("id_epicrisis").excluida, ap.ejemplos(con)
    assert "PEND" not in d.index and d["IGUAL-1"] == "" and d["IGUAL-2"] == ap.REPETIDA
    assert d["CONTRA-1"] == d["CONTRA-2"] == "El mismo texto tiene decisiones distintas" and "reservado" in d["RESERVA"]
    assert e.id_epicrisis.tolist() == ["IGUAL-1"]


def test_las_historias_de_un_usuario_solo_ensenan_si_se_declaran_inventadas():
    with almacen.conexion() as con:
        _historia(con, "PROPIA", [(202, "sí", None)])
        _historia(con, "CARGADA-1", [(202, "sí", None)], origen="lote")
        declaradas = ap.de_usuarios(ap.decisiones(con)).huella.tolist()
        _historia(con, "CARGADA-2", [(202, "sí", None)], origen="lote")           # se cargó después de la declaración
        assert ap.ejemplos(con).id_epicrisis.tolist() == ["PROPIA"]
        assert ap.ejemplos(con, declaradas).id_epicrisis.tolist() == ["PROPIA", "CARGADA-1"]


def test_la_declaracion_de_las_historias_de_un_usuario_se_pide_en_cada_version():
    with almacen.conexion() as con:
        _historia(con, "PROPIA", [(202, "sí", None)])
        _historia(con, "CARGADA", [(202, "sí", None)], origen="lote")
        declaradas = ap.de_usuarios(ap.decisiones(con)).huella.tolist()
        con.execute("INSERT INTO versiones_modelo VALUES (1, 'vigente', 'v', 's', 's', 0, 2, 2, 0, 1, '{}', 'Ana', '2026-12-23')")
        con.executemany("INSERT INTO ejemplos_version VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [(f.huella, f.id_epicrisis, f.texto, f.variables, f.y, f.id_ev, f.simulada, f.origen)
                         for f in ap.ejemplos(con, declaradas).itertuples()])
        assert ap.ejemplos(con).id_epicrisis.tolist() == ["PROPIA"]
        assert set(ap.ejemplos(con, declaradas).id_epicrisis) == {"PROPIA", "CARGADA"}
        con.execute("DELETE FROM epicrisis")                                      # de un usuario no se aprende de lo borrado
        assert ap.ejemplos(con, declaradas).id_epicrisis.tolist() == ["PROPIA"]


def test_si_un_usuario_carga_un_texto_del_prototipo_ensena_la_del_prototipo():
    with almacen.conexion() as con:
        _historia(con, "CARGADA", [(202, "sí", None)], origen="lote", texto="El mismo texto.")
        _historia(con, "PROPIA", [(202, "sí", None)], texto="El mismo texto.")
        d = ap.decisiones(con).set_index("id_epicrisis").excluida
        assert d["CARGADA"] == ap.REPETIDA and d["PROPIA"] == "" and ap.ejemplos(con).id_epicrisis.tolist() == ["PROPIA"]


def test_reabrir_cambiar_o_borrar_despues_de_aprender(etapa):
    etapa("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Prueba", enterado=True)
        antes = ap.ejemplos(con)
        assert not antes.nueva.any()                                              # la versión en uso ya conoce todas
        una_fila = almacen.identificados(con, practica=True).groupby("id_epicrisis").filter(lambda g: len(g) == 1)
        si = una_fila[una_fila.estado == "confirmado"]
        reabierta, cambiada, borrada = si.iloc[0], si.iloc[1], si.iloc[2]
        almacen.volver_a_pendiente(con, int(reabierta.id), "Ana")
        almacen.no_confirmar(con, int(cambiada.id), SIN["C1"], "Ana")
        con.execute("DELETE FROM epicrisis WHERE id_epicrisis = ?", (borrada.id_epicrisis,))
        e = ap.ejemplos(con).set_index("id_epicrisis")
    assert reabierta.id_epicrisis not in e.index                                  # una decisión reabierta deja de enseñar
    assert e.loc[cambiada.id_epicrisis, "nueva"] and e.loc[cambiada.id_epicrisis, "y"] == 0 and e.nueva.sum() == 1
    assert not e.loc[borrada.id_epicrisis, "nueva"]                               # de lo borrado queda la copia de la versión
    assert len(e) == len(antes) - 1 and e.huella.is_unique


# ---------------------------------------------------------------- versión candidata
def test_sin_decisiones_la_version_seria_igual_al_modelo_inicial(etapa, tmp_path):
    etapa("inicial")
    X, y, _ = ap._iniciales()
    ruta = rutas.dir_versiones() / "version_999.joblib"
    ficha = entrenar(X, y, ruta, "demostracion", {"datos": "prueba"}, idioma="español", pesos=np.ones(len(y)))
    T = ap._tabla_reservadas(ap._reservadas())
    igual = detector.cargar(ruta, ficha["sha256"]).probabilidades(T)
    np.testing.assert_allclose(igual, detector.cargar().probabilidades(T), atol=1e-9)


def test_la_comparacion_de_la_candidata_se_puede_recalcular(etapa):
    etapa("candidata")
    with almacen.conexion() as con:
        f = ap.candidata(con)
        ejemplos = pd.read_sql_query("SELECT * FROM ejemplos_version WHERE version = 1", con)
        assert ap.en_uso(con) is None                                             # entrenar no cambia el modelo en uso
    c = json.loads(f["comparacion"])
    r = practica.historias(practica.N_COMPARACION, practica.SEMILLA_COMPARACION, "comparacion")
    T = ap._tabla_reservadas(r)
    marca = {"actual": detector.cargar().probabilidades(T) >= 0.5, "nueva": detector.cargar(*ap.como_abrir(f)).probabilidades(T) >= 0.5}
    for v, m in marca.items():
        assert c["medidas"]["sensibilidad"][v] == pytest.approx(recall_score(r.y, m), abs=1e-4)
        assert c["medidas"]["vpp"][v] == pytest.approx(precision_score(r.y, m), abs=1e-4)
        assert c["medidas"]["previas"][v] == pytest.approx(m[(r.y == 0) & (r.id_previo > 0)].mean(), abs=1e-4)
        assert c["medidas"]["otras"][v] == pytest.approx(m[r.dificultad.str.contains("otras palabras")].mean(), abs=1e-4)
    for v, det in (("actual", detector.cargar()), ("nueva", detector.cargar(*ap.como_abrir(f)))):
        primero = [p[0]["id_ev"] if p else None for p in det.anexo02.proponer(r.text.tolist())]
        bien = sum(str(i) in ids.split(";") for i, ids in zip(primero, r.id_ev) if ids)
        assert c["evento"][f"cumplen_{v}"] == bien and c["evento"][v] == pytest.approx(bien / r.y.sum(), abs=1e-4)
    assert f["n_decisiones"] == f["n_nuevas"] == f["n_simuladas"] == len(ejemplos) == c["acuerdo"]["n"] and f["n_usuarios"] == 0
    assert c["n"] == 400 and c["con_evento"] == r.y.sum() and 0 <= c["acuerdo"]["nueva"] <= len(ejemplos)


def test_la_candidata_se_entrena_desde_cero_con_las_decisiones_y_su_peso(etapa, tmp_path):
    """Se entrena aparte, con las 600 iniciales y los ejemplos que guardó la versión, y los dos modelos dan lo mismo."""
    etapa("candidata")
    with almacen.conexion() as con:
        nueva = detector.cargar(*ap.como_abrir(ap.candidata(con)))
        d = pd.read_sql_query("SELECT * FROM ejemplos_version WHERE version = 1 ORDER BY rowid", con)
    (Xi, yi, ids), T = ap._iniciales(), ap._tabla_reservadas(ap._reservadas())
    X = pd.concat([Xi, ap._tabla(d)], ignore_index=True)
    pipe, _, _ = construir_pipeline()
    pipe.fit(X, np.r_[yi, d.y], clf__sample_weight=np.r_[np.ones(600), np.full(len(d), 5.0)])
    np.testing.assert_allclose(nueva.probabilidades(T), pipe.predict_proba(T)[:, 1], atol=1e-9)
    anexo02_texto.entrenar(X.text, ids + d.id_ev.tolist(), tmp_path / "otro.joblib", "")
    otro = joblib.load(tmp_path / "otro.joblib")
    np.testing.assert_allclose(nueva.anexo02.pipe.predict_proba(T.text), otro["pipe"].predict_proba(T.text), atol=1e-9)


def test_la_validacion_cruzada_no_lee_lo_que_predice(etapa, monkeypatch):
    class Memoria:
        """Modelo falso: marca solo las historias que leyó al entrenar."""
        def fit(self, X, y, **kw):
            self.leidas = set(X.text)

        def predict_proba(self, X):
            p = X.text.isin(self.leidas).to_numpy(dtype=float)
            return np.c_[1 - p, p]

    etapa("decidida")
    monkeypatch.setattr(ap, "construir_pipeline", lambda: (Memoria(), None, None))
    with almacen.conexion() as con:
        e = ap.ejemplos(con)
    con_evento = e[e.y == 1]
    a = ap._acuerdo(detector.cargar(), con_evento, e[e.y == 0], ap._iniciales())
    assert a["n"] == len(con_evento) and a["nueva"] == 0


def test_los_cambios_de_marca_dicen_si_la_candidata_aprendio_de_la_historia():
    def modelo(p):
        return SimpleNamespace(probabilidades=lambda X: np.full(len(X), p))

    with almacen.conexion() as con:
        for nombre, origen in (("LEIDA", "demo"), ("NUEVA", "demo"), ("PRACTICA", PRAC)):
            _historia(con, nombre, [], origen=origen, texto=f"Texto de {nombre}.")
        c = ap._cambios(con, modelo(0.2), modelo(0.8), {ap.huella_texto("Texto de LEIDA.")})
        assert c["n"] == 2 and {f["id_epicrisis"]: f["usada"] for f in c["filas"]} == {"LEIDA": True, "NUEVA": False}
        assert ap._cambios(con, modelo(0.6), modelo(0.8), set())["filas"] == []


def test_las_cifras_del_readme_sobre_la_muestra_y_el_peso(etapa):
    """README, sección 14: qué aporta la muestra de no marcadas y qué pesos se probaron, con la tanda 1."""
    etapa("decidida")
    with almacen.conexion() as con:
        e, marca = ap.ejemplos(con), almacen.detecciones(con, practica=True).set_index("id_epicrisis").marca
    (Xi, yi, _), r = ap._iniciales(), ap._reservadas()
    T, y = ap._tabla_reservadas(r), r.y.to_numpy() == 1

    def marcadas(d, peso):
        pipe, _, _ = construir_pipeline()
        pipe.fit(ap._juntar(Xi, ap._tabla(d)), np.r_[yi, d.y], clf__sample_weight=np.r_[np.ones(len(yi)), np.full(len(d), float(peso))])
        return pipe.predict_proba(T)[:, 1] >= 0.5

    solo = e[e.id_epicrisis.map(marca) == 1]
    inicial, sin_muestra, con_muestra = detector.cargar().probabilidades(T) >= 0.5, marcadas(solo, 5), marcadas(e, 5)
    assert (len(solo), len(e)) == (41, 55)
    assert [m[y].mean() for m in (inicial, sin_muestra, con_muestra)] == pytest.approx([0.876, 0.855, 0.891], abs=0.001)
    m = ap._comparar((sin_muestra & y, y), (con_muestra & y, y))
    assert m["lectura"] == "mejora" and (m["li"], m["ls"]) == pytest.approx((0.005, 0.070), abs=0.001)
    assert {ap._comparar((inicial & y, y), (x & y, y))["lectura"] for x in (sin_muestra, con_muestra)} == {"sin diferencia clara"}
    for peso, sensibilidad, vpp in ((1, 0.907, 0.788), (3, 0.886, 0.799), (10, 0.891, 0.811)):
        x = marcadas(e, peso)
        assert (x[y].mean(), y[x].mean()) == pytest.approx((sensibilidad, vpp), abs=0.001)


def test_el_intervalo_es_pareado_y_del_95_por_ciento():
    """De 100 historias con evento, una versión detecta 60 y la otra, esas y 30 más. El error estándar pareado de la diferencia es
    √((0.30 − 0.30²) / 100) = 0.0458, y el intervalo se aparta 1.96 veces ese valor: 0.0898 a cada lado."""
    y, a, b = np.ones(100, dtype=bool), np.arange(100) < 60, np.arange(100) < 90
    m = ap._comparar((a, y), (b, y))
    assert (m["ls"] - m["li"]) / 2 == pytest.approx(0.0898, abs=0.006)


def test_medir_con_un_ejemplo_hecho_a_mano():
    y = np.repeat([1, 0], 100)
    previa, otras = np.r_[np.zeros(100), np.ones(50), np.zeros(50)], np.r_[np.ones(20), np.zeros(180)]
    actual = np.r_[np.ones(60), np.zeros(40), np.ones(40), np.zeros(60)]          # 60 de 100 con evento; 40 marcadas por error
    nueva = np.r_[np.ones(90), np.zeros(10), np.zeros(100)]                       # 90 de 100 con evento; ninguna por error
    m = ap.medir(y, previa, otras, actual, nueva)
    assert (m["sensibilidad"]["actual"], m["sensibilidad"]["nueva"]) == (0.6, 0.9)
    assert (m["vpp"]["actual"], m["vpp"]["nueva"], m["vpp"]["n_actual"], m["vpp"]["n_nueva"]) == (0.6, 1.0, 100, 90)
    assert (m["previas"]["actual"], m["previas"]["nueva"], m["previas"]["n_actual"]) == (0.8, 0.0, 50)
    assert [m[k]["lectura"] for k in ("sensibilidad", "vpp", "previas", "otras")] == ["mejora"] * 3 + ["sin diferencia clara"]
    al_reves = ap.medir(y, previa, otras, nueva, actual)
    assert [al_reves[k]["lectura"] for k in ("sensibilidad", "vpp", "previas")] == ["empeora"] * 3
    assert al_reves["sensibilidad"]["li"] == pytest.approx(-m["sensibilidad"]["ls"], abs=1e-3)
    assert ap.empeora({"medidas": al_reves}) == [ap.MEDIDAS[k][0] for k in ("sensibilidad", "vpp", "previas")]


def test_medir_el_id_de_evento_con_un_ejemplo_hecho_a_mano():
    def modelo(*propuestas):
        return SimpleNamespace(anexo02=SimpleNamespace(proponer=lambda _: [[{"id_ev": i}] if i else [] for i in propuestas]))

    ids = ["202"] * 50 + ["202;602"] * 50 + [""] * 100                            # las 100 últimas no tienen evento y no cuentan
    actual = modelo(*[202] * 50, *[206] * 25, *[None] * 25, *[202] * 100)
    nueva = modelo(*[202] * 50, *[602] * 50, *[206] * 100)
    m = ap.medir_id(ids, [""] * 200, actual, nueva)
    assert (m["cumplen_actual"], m["cumplen_nueva"], m["n_actual"], m["n_nueva"], m["lectura"]) == (50, 100, 100, 100, "mejora")
    al_reves = ap.medir_id(ids, [""] * 200, nueva, actual)
    assert ap.empeora({"medidas": {}, "evento": al_reves}) == ["Primer Id. de Evento propuesto correcto"]
    assert ap.medir_id(ids, [""] * 200, actual, SimpleNamespace(anexo02=None)) is None and ap.empeora({"medidas": {}}) == []


def test_hace_falta_un_minimo_de_decisiones_y_decidir_la_candidata_anterior(etapa):
    with almacen.conexion() as con:
        for i in range(ap.MIN_NUEVAS - 1):
            _historia(con, f"H-{i}", [(202, "sí", None)])
    with pytest.raises(ap.ErrorAprendizaje, match="Hay 9 historias decididas nuevas y se necesitan 10"):
        ap.entrenar_candidata("Ana")
    etapa("candidata")
    with pytest.raises(ap.ErrorAprendizaje, match="sin decidir"):
        ap.entrenar_candidata("Ana")


def test_una_segunda_persona_no_entrena_a_la_vez(etapa):
    etapa("decidida")
    with ap._CANDADO:
        with pytest.raises(ap.ErrorAprendizaje, match="Otra persona"):
            ap.entrenar_candidata("Ana")


# ---------------------------------------------------------------- decisión de una persona
@pytest.mark.parametrize("responsable, nota, dice", [
    ("", "Razón", "nombre"), ("Sin nombre", "Razón", "nombre"), (" revisor  1 ", "Razón", "nombre"), (ap.SIMULACION, "Razón", "persona"),
    ("Ana", " ", "razón")])
def test_la_decision_lleva_nombre_y_razon(etapa, responsable, nota, dice):
    etapa("candidata")
    with almacen.conexion() as con:
        for accion in (ap.aprobar, ap.rechazar):
            with pytest.raises(ap.ErrorAprendizaje, match=dice):
                accion(con, 1, responsable, nota)
        with pytest.raises(ap.ErrorAprendizaje, match=dice):
            ap.volver(con, 0, responsable, nota)
        assert ap.candidata(con)["version"] == 1 and ap.en_uso(con) is None


def test_si_empeora_hay_que_declararlo_y_queda_escrito(etapa):
    etapa("candidata")
    with almacen.conexion() as con:
        c = json.loads(ap.candidata(con)["comparacion"])
        c["medidas"]["sensibilidad"]["lectura"] = "empeora"
        con.execute("UPDATE versiones_modelo SET comparacion = ?", (json.dumps(c),))
        with pytest.raises(ap.ErrorAprendizaje, match="Empeora: Sensibilidad"):
            ap.aprobar(con, 1, "Ana", "Razón")
        ap.aprobar(con, 1, "Ana", "Razón", enterado=True)
        assert "se aprobó aunque empeora: Sensibilidad" in ap.decisiones_de_versiones(con).nota.iloc[0]


def test_aprobar_volver_y_empezar_de_nuevo(etapa):
    etapa("candidata")
    inicial = detector.cargar().sha256
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Marca menos por error")
    fila, _ = ap.modelo_en_uso()
    en_uso = ap.detector_en_uso()
    assert fila["version"] == 1 and en_uso.sha256 == fila["sha256"] != inicial and en_uso.anexo02 is not None
    r = ap.cargar_practica()                                                      # la tanda siguiente la procesa la versión 1
    ap.simular_decisiones()
    with almacen.conexion() as con:
        dets = almacen.detecciones(con, practica=True)
        numero = dets.id_epicrisis.map(practica.numero_de)
        assert r["tanda"] == 2 and set(dets[numero == 1].modelo_sha256) == {inicial} and set(dets[numero == 2].modelo_sha256) == {en_uso.sha256}
        s = ap.seguimiento(con, inicial).set_index("version")
        assert s.index.tolist() == [0, 1] and s.loc[1, "marcadas"] == r["marcadas"] and s.loc[1, "no_marcadas"] == r["muestra"]
        with pytest.raises(ap.ErrorAprendizaje, match="ya no espera"):
            ap.aprobar(con, 1, "Ana", "Otra vez")
        ap.volver(con, 0, "Ana", "Se revisa")
        assert ap.en_uso(con) is None
        with pytest.raises(ap.ErrorAprendizaje, match="ya está en uso"):
            ap.volver(con, 0, "Ana", "Se revisa")
        ap.volver(con, 1, "Ana", "Se restituye")
        assert ap.en_uso(con)["version"] == 1
        assert ap.decisiones_de_versiones(con).accion.tolist() == ["restituida", "restituida", "aprobada", "entrenada"]
    assert ap.reiniciar() == (1, 120, 0)
    with almacen.conexion() as con:
        assert ap.versiones(con).empty and almacen.detecciones(con, practica=True).empty and ap.siguiente_tanda(con) == 1
        assert {"version_aprobada", "aprendizaje_reiniciado"} <= set(almacen.bitacora(con).accion)      # la bitácora se conserva
    assert not list(rutas.dir_versiones().iterdir()) and ap.detector_en_uso().sha256 == inicial


def test_una_version_rechazada_no_entra_en_uso_y_sus_decisiones_siguen_disponibles(etapa):
    etapa("candidata")
    with almacen.conexion() as con:
        ap.rechazar(con, 1, "Ana", "No convence")
        assert ap.en_uso(con) is None and ap.candidata(con) is None and ap.ejemplos(con).nueva.all()
        with pytest.raises(ap.ErrorAprendizaje, match="ya estuvo en uso"):
            ap.volver(con, 1, "Ana", "Razón")


def test_si_dos_personas_deciden_a_la_vez_vale_la_primera(etapa):
    """La segunda espera su turno y encuentra la versión ya decidida: no la cambia ni queda anotada."""
    etapa("candidata")
    dicho = []

    def rechazar():
        try:
            with almacen.conexion() as otra:
                ap.rechazar(otra, 1, "Luis", "Razón")
        except ap.ErrorAprendizaje as e:
            dicho.append(str(e))

    segunda = threading.Thread(target=rechazar)
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
        segunda.start()
        segunda.join(1)
        assert segunda.is_alive()                                   # espera a que Ana termine
    segunda.join(20)
    with almacen.conexion() as con:
        assert dicho == ["Esa versión ya no espera una decisión."] and ap.en_uso(con)["version"] == 1
        assert ap.decisiones_de_versiones(con).accion.tolist() == ["aprobada", "entrenada"]


def test_dos_acciones_a_la_vez_no_se_contradicen(etapa):
    """Dos personas simulan a la vez y dos cargan una tanda a la vez: el resultado es el de una sola simulación y el de dos
    tandas distintas."""
    def a_la_vez(accion):
        salida, juntos = [], threading.Barrier(2)

        def corre():
            juntos.wait()
            salida.append(accion())
        hilos = [threading.Thread(target=corre) for _ in range(2)]
        for h in hilos:
            h.start()
        for h in hilos:
            h.join(60)
        return salida

    def ensenan():
        with almacen.conexion() as con:
            return ap.decisiones(con)[["id_epicrisis", "y", "id_ev", "excluida"]].values.tolist()

    etapa("cargada")
    ap.simular_decisiones()
    una = ensenan()
    etapa("cargada_otra")
    assert sorted(a_la_vez(ap.simular_decisiones)) == [0, 60] and ensenan() == una
    assert sorted(r["tanda"] for r in a_la_vez(ap.cargar_practica)) == [2, 3]


def test_borrar_todo_espera_al_entrenamiento_en_curso(etapa):
    """Quien borra todo mientras otra persona entrena espera a que termine: no queda después una copia de lo borrado."""
    etapa("decidida")
    entrena = threading.Thread(target=ap.entrenar_candidata, args=("Ana",))
    entrena.start()
    limite = time.monotonic() + 20
    while not ap._CANDADO.locked() and time.monotonic() < limite:
        time.sleep(0.005)
    versiones, historias, _ = ap.reiniciar(todo=True)
    entrena.join(60)
    with almacen.conexion() as con:
        assert versiones == 1 and historias == 60 and ap.versiones(con).empty
        assert con.execute("SELECT COUNT(*) FROM ejemplos_version").fetchone()[0] == 0
    assert not list(rutas.dir_versiones().iterdir())


def test_borrar_todo_no_deja_el_texto_en_el_archivo_de_la_base(etapa):
    etapa("decidida")
    frase = "Frase inventada que no debe quedar en el archivo."
    with almacen.conexion() as con:
        _historia(con, "CARGADA", [(202, "sí", None)], origen="usuario", texto=frase)
    with almacen.conexion() as con:
        con.execute("PRAGMA secure_delete = OFF")                                 # así se borraba antes: el texto queda en el espacio libre
        con.execute("DELETE FROM epicrisis")
    assert frase.encode() in almacen.ruta_base().read_bytes()
    ap.reiniciar(todo=True)
    assert frase.encode() not in almacen.ruta_base().read_bytes()


def test_no_se_aprueba_si_la_version_en_uso_cambio_despues_de_entrenar(etapa):
    etapa("candidata")
    with almacen.conexion() as con:
        con.execute("UPDATE versiones_modelo SET origen = 7")
        with pytest.raises(ap.ErrorAprendizaje, match="la comparación ya no vale"):
            ap.aprobar(con, 1, "Ana", "Razón")


# ---------------------------------------------------------------- qué archivos se abren
def test_un_archivo_cambiado_no_se_abre_aunque_su_ficha_diga_lo_mismo(etapa):
    etapa("candidata")
    ruta = rutas.dir_versiones() / "version_001.joblib"
    _reescribir(ruta, ruta.read_bytes() + b"x")
    with almacen.conexion() as con:
        with pytest.raises(detector.ErrorModelo, match="no coincide"):
            ap.aprobar(con, 1, "Ana", "Razón")
        assert ap.en_uso(con) is None
        con.execute("UPDATE versiones_modelo SET estado = 'vigente'")
    with pytest.raises(detector.ErrorModelo, match="no coincide"):                        # no cambia de modelo en silencio
        ap.detector_en_uso()


@pytest.mark.parametrize("queda", ["falta", "cambió", "cambió con su ficha"])
def test_no_entra_en_uso_una_version_sin_su_modelo_del_id_de_evento(etapa, queda):
    etapa("candidata")
    ruta = anexo02_texto.ruta_companero(rutas.dir_versiones() / "version_001.joblib")
    if queda == "falta":
        ruta.unlink()
    elif queda == "cambió":
        ruta.write_bytes(ruta.read_bytes() + b"x")
    else:                                     # se pone el del modelo inicial: abre bien, y solo lo descubre la huella que guarda la base
        _reescribir(ruta, anexo02_texto.ruta_companero(rutas.ruta_modelo_demo()).read_bytes())
    with almacen.conexion() as con:
        with pytest.raises(ap.ErrorAprendizaje, match="Id. de Evento de esa versión falta o cambió"):
            ap.aprobar(con, 1, "Ana", "Razón")
        con.execute("UPDATE versiones_modelo SET estado = 'anterior'")
        with pytest.raises(ap.ErrorAprendizaje, match="Id. de Evento de esa versión falta o cambió"):
            ap.volver(con, 1, "Ana", "Razón")
        assert ap.en_uso(con) is None


def test_un_modelo_que_no_se_puede_abrir_se_avisa_y_no_detiene_el_sistema(etapa):
    """Es lo que pasa si el archivo se guardó incompleto o con otra versión de las bibliotecas: su huella coincide y no abre."""
    etapa("candidata")
    ruta = rutas.dir_versiones() / "version_001.joblib"
    companero = anexo02_texto.ruta_companero(ruta)
    with almacen.conexion() as con:
        f = ap.candidata(con)
        det = detector.cargar(ruta, f["sha256"], _reescribir(companero, companero.read_bytes()[:2000]))
        assert det.anexo02 is None and any("no se puede abrir" in a for a in det.avisos)     # sin él, el detector sigue
        with pytest.raises(detector.ErrorModelo, match="no se puede abrir"):
            detector.cargar(ruta, _reescribir(ruta, ruta.read_bytes()[:2000]), f["sha256_anexo02"])
        ruta.with_suffix(".ficha.json").write_text("{", encoding="utf-8")
        with pytest.raises(detector.ErrorModelo, match="ficha del modelo no se puede leer"):
            ap.aprobar(con, 1, "Ana", "Razón")
        assert ap.en_uso(con) is None


def test_solo_se_abren_archivos_de_la_carpeta_de_versiones(etapa):
    etapa("candidata")
    with almacen.conexion() as con:
        con.execute("UPDATE versiones_modelo SET archivo = '../../otra/' || archivo")
        assert ap.como_abrir(ap.candidata(con))[0] == rutas.dir_versiones() / "version_001.joblib"


def test_el_servidor_abre_la_version_aprendida_y_ninguna_otra(etapa, monkeypatch, tmp_path):
    etapa("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
        f = ap.en_uso(con)
    monkeypatch.setenv("PROTOTIPO_SERVIDOR", "1")
    assert ap.detector_en_uso().sha256 == f["sha256"]
    ruta = rutas.dir_versiones() / f["archivo"]
    with pytest.raises(detector.ErrorModelo, match="--sha256"):                           # sin la huella que guarda la base, tampoco
        detector.cargar(ruta)
    for x in (ruta, ruta.with_suffix(".ficha.json")):
        shutil.copy(x, tmp_path)
    with pytest.raises(detector.ErrorModelo, match="solo se abre el modelo de demostración"):
        detector.cargar(tmp_path / ruta.name, f["sha256"])
    ficha = json.loads(ruta.with_suffix(".ficha.json").read_text(encoding="utf-8"))
    ruta.with_suffix(".ficha.json").write_text(json.dumps({**ficha, "tipo": "local"}), encoding="utf-8")
    with pytest.raises(detector.ErrorModelo, match="solo se abre el modelo de demostración"):
        ap.detector_en_uso()


def test_el_lote_usa_la_version_en_uso(etapa, tmp_path, capsys):
    etapa("candidata")
    entrada = tmp_path / "entrada.csv"
    pd.DataFrame({"id_epicrisis": ["H-1"], "texto": [modelo_demo.generar_epicrisis(1, 9).text.iloc[0]]}).to_csv(entrada, index=False)
    huellas = []
    for aprobar in (False, True):
        with almacen.conexion() as con:
            if aprobar:
                ap.aprobar(con, 1, "Ana", "Razón")
            esperada = ap.en_uso(con)["sha256"] if aprobar else detector.cargar().sha256
        assert lote.main([str(entrada), str(tmp_path / "salida.csv")]) == 0
        huellas.append(pd.read_csv(tmp_path / "salida.csv").modelo_sha256.iloc[0])
        assert huellas[-1] == esperada
    assert huellas[0] != huellas[1]
    assert lote.main([str(entrada), str(tmp_path / "salida.csv"), "--sha256", huellas[1]]) == 0          # la huella de la que está en uso
    assert lote.main([str(entrada), str(tmp_path / "salida.csv"), "--sha256", huellas[0]]) == 2          # la del modelo inicial, ya no
    assert "no es la de la versión en uso" in capsys.readouterr().err


def test_consultar_el_modelo_en_uso_no_crea_la_base(etapa):
    etapa("inicial")
    almacen.ruta_base().unlink(missing_ok=True)
    assert ap.modelo_en_uso()[0] is None and not almacen.ruta_base().exists()


def test_con_el_modelo_de_la_tesis_el_aprendizaje_queda_apagado(etapa, monkeypatch, tmp_path):
    etapa("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
    local = tmp_path / "modelo_local.joblib"
    monkeypatch.setenv("PROTOTIPO_MODELO", str(local))
    assert not ap.disponible() and ap.modelo_en_uso() == (None, (local, None, None))
    with pytest.raises(ap.ErrorAprendizaje, match="solo funciona con el modelo de demostración"):
        ap.entrenar_candidata("Ana")


# ---------------------------------------------------------------- la página
def _pestana(at, nombre="Aprendizaje"):
    return next(t for t in at.tabs if t.label == nombre)


def _boton(at, texto):
    return next(b for b in _pestana(at).button if b.label.startswith(texto))


def _avisos(at, nombre="Aprendizaje"):
    t = _pestana(at, nombre)
    return " ".join(x.value for tipo in ("success", "info", "warning", "error") for x in t.get(tipo))


@pytest.fixture
def pagina(etapa, monkeypatch):
    def abrir(nombre):
        etapa(nombre)
        monkeypatch.setenv("PROTOTIPO_SERVIDOR", "1")
        monkeypatch.setenv("PROTOTIPO_CONTENEDOR", "1")
        return AppTest.from_file(str(APP), default_timeout=90).run()
    return abrir


def _campo(at, clave):
    """El campo cuya clave empieza así: la de una versión lleva después su huella."""
    return next(x for x in _pestana(at).text_input if str(x.key).startswith(clave))


def _formularios(bloque):
    """Si la tecla Intro envía cada formulario, por su nombre."""
    r = {}
    for h in getattr(bloque, "children", {}).values():
        p = getattr(h, "proto", None)
        if type(p).__name__ == "Block" and p.HasField("form"):
            r[p.form.form_id] = p.form.enter_to_submit
        r |= _formularios(h)
    return r


def _otra_version_1(solo_el_id):
    """Alguien empieza de nuevo, decide la misma tanda de otra manera y entrena otra versión, que vuelve a ser la 1. Si solo cambian
    los Id. de Evento, el modelo principal sale igual y el segundo no."""
    ap.reiniciar()
    ap.cargar_practica()
    ap.simular_decisiones()
    with almacen.conexion() as con:
        ide = almacen.identificados(con, practica=True)
        for f in ide[ide.estado == "confirmado"].head(None if solo_el_id else 25).itertuples():
            if solo_el_id:
                almacen.volver_a_pendiente(con, int(f.id), "Luis")
                almacen.confirmar(con, int(f.id), 202 if f.id_ev_final == 602 else 602, "Hospitalización", "MEDICINA", "2026-12-24", "Luis")
            else:
                almacen.no_confirmar(con, int(f.id), SIN["C1"], "Luis")
    assert ap.entrenar_candidata("Luis") == 1


def _cifra(at, nombre):
    return next(m.value for m in _pestana(at).metric if m.label == nombre)


def test_recorrido_completo_en_la_pagina(pagina):
    at = pagina("inicial")
    assert not at.exception and _boton(at, "Entrenar la versión").disabled
    at = _boton(at, "Cargar la tanda 1 (60 historias)").click().run()
    assert "Tanda 1 de práctica" in _avisos(at) and _boton(at, "Entrenar la versión").disabled
    (flotante,) = [t.value for t in at.toast]                                      # el aviso completo queda arriba
    assert flotante.startswith("Tanda 1 de práctica") and len(flotante) <= vista_aprendizaje.FLOTANTE
    at = _boton(at, "Simular las").click().run()
    assert "No las tomó una persona" in _avisos(at)
    at = _boton(at, "Entrenar la versión").click().run()
    assert not at.exception and "Versión 1 entrenada" in _avisos(at)
    pasos = " ".join(e.proto.body for e in _pestana(at).get("html"))
    assert "3 medidas mejoran; 2 sin diferencia clara." in pasos                  # las cuatro medidas y la del Id. de Evento
    _campo(at, "ap_nota_1").input("Marca menos por error.")
    at = _boton(at, "Aprobar y poner en uso").click().run()                       # “Revisor 1” no es un nombre
    assert "se escribe en “Revisor”" in _avisos(at) and "se escribe en “Revisor”" in at.toast[0].value
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_1").input(" ")
    at = _boton(at, "Aprobar y poner en uso").click().run()
    assert "Falta escribir la razón" in _avisos(at)
    _campo(at, "ap_nota_1").input("Marca menos por error.")
    at = _boton(at, "Aprobar y poner en uso").click().run()
    assert not at.exception and "Versión 1 en uso" in _avisos(at)
    lateral = " ".join(e.proto.body for e in at.sidebar.get("html"))
    assert "versión\u00a01" in lateral and "Sin valor clínico" in lateral
    assert _cifra(at, "Historias que enseñan") == "55" and _cifra(at, "De ellas, nuevas") == "0"


@pytest.mark.parametrize("texto,corto", [
    ("Versión 1 en uso.", "Versión 1 en uso."),
    ("Tanda 1 de práctica: 60 historias inventadas. El modelo en uso marcó 44. A “2 · Validar” pasaron esas y 16 no marcadas.",
     "Tanda 1 de práctica: 60 historias inventadas. El modelo en uso marcó 44."),
    ("Falta el modelo del Id. de Evento. Se rechaza.", "Falta el modelo del Id. de Evento. Se rechaza."),
    ("palabra " * 20 + "final.", "palabra " * 11 + "palabra…")])
def test_el_aviso_flotante_cabe_entero(texto, corto):
    """Si no cabe, Streamlit lo corta y agrega un botón en inglés."""
    assert vista_aprendizaje._corto(texto) == corto and len(corto) <= vista_aprendizaje.FLOTANTE


def test_nadie_aprueba_en_la_pagina_una_version_que_no_vio(pagina):
    """Ana mira la versión 1. Mientras tanto, Luis la rechaza y entrena la 2. El botón de Ana no aprueba la 2."""
    at = pagina("candidata")
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_1").input("Marca menos por error.")
    with almacen.conexion() as con:
        ap.rechazar(con, 1, "Luis", "No convence")
    assert ap.entrenar_candidata("Luis") == 2
    at = _boton(at, "Aprobar y poner en uso").click().run()
    with almacen.conexion() as con:
        assert ap.en_uso(con) is None and ap.candidata(con)["version"] == 2
    assert not at.exception and "Versión 1 ya se decidió o se borró desde otra página" in _avisos(at)
    with almacen.conexion() as con:
        ap.aprobar(con, 2, "Luis", "Convence")
        ap.volver(con, 0, "Luis", "Se revisa")
    assert "ya se decidió" in _avisos(at.run())


@pytest.mark.parametrize("solo_el_id", [False, True])
def test_nadie_aprueba_otra_version_que_lleva_el_mismo_numero(pagina, solo_el_id):
    """Ana mira la versión 1. Luis empieza de nuevo y entrena otra, que también es la 1. El botón de Ana no aprueba la de Luis."""
    at = pagina("candidata")
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_1").input("Marca menos por error.")
    with almacen.conexion() as con:
        vista = dict(ap.candidata(con))
    _otra_version_1(solo_el_id)
    with almacen.conexion() as con:
        otra = dict(ap.candidata(con))
        assert (otra["sha256"] == vista["sha256"]) == solo_el_id and otra["sha256_anexo02"] != vista["sha256_anexo02"]
        for accion in (ap.aprobar, ap.rechazar):                                   # la regla tampoco lo permite
            with pytest.raises(ap.ErrorAprendizaje, match="ya no espera una decisión"):
                accion(con, 1, "Ana", "Razón", vista=ap.identidad(vista))
    at = _boton(at, "Aprobar y poner en uso").click().run()
    with almacen.conexion() as con:
        assert ap.en_uso(con) is None and dict(ap.candidata(con)) == otra
    assert not at.exception and "Versión 1 ya se decidió o se borró desde otra página" in _avisos(at)
    _campo(at, "ap_nota_1").input("Ahora sí se miró.")
    at = _boton(at, "Aprobar y poner en uso").click().run()
    if "Para aprobarla se marca" in _avisos(at):
        next(c for c in _pestana(at).checkbox if c.label.startswith("Se conoce este resultado")).check()
        at = _boton(at, "Aprobar y poner en uso").click().run()
    with almacen.conexion() as con:
        assert not at.exception and ap.identidad(ap.en_uso(con)) == ap.identidad(otra)


def test_nadie_vuelve_a_otra_version_que_lleva_el_mismo_numero(pagina):
    """Ana elige volver a la versión 1. Antes de que pulse, otra versión 1, que también estuvo en uso, reemplaza a la que veía."""
    def estuvo_en_uso(quien):
        with almacen.conexion() as con:
            ap.aprobar(con, 1, quien, "Razón", enterado=True)
            ap.volver(con, 0, quien, "Se revisa")
            return ap.identidad(con.execute("SELECT * FROM versiones_modelo").fetchone())
    at = pagina("candidata")
    vista = estuvo_en_uso("Ana")
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_volver").input("Vuelve la 1.")
    _otra_version_1(solo_el_id=True)
    otra = estuvo_en_uso("Luis")
    with almacen.conexion() as con:
        with pytest.raises(ap.ErrorAprendizaje, match="ya estuvo en uso"):
            ap.volver(con, 1, "Ana", "Razón", vista=vista)
    at = _boton(at, "Ponerla en uso").click().run()
    with almacen.conexion() as con:
        assert not at.exception and ap.en_uso(con) is None
        ap.volver(con, 1, "Ana", "Ahora sí se miró", vista=otra)
        assert ap.en_uso(con)["version"] == 1


def test_volver_al_inicial_no_retira_otra_version_de_mismo_numero(pagina):
    """Ana ve en uso la versión 1 y elige el modelo inicial. Antes de que pulse, Luis pone en uso otra versión 1."""
    at = pagina("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón", enterado=True)
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_volver").input("Vuelve el inicial.")
    _otra_version_1(solo_el_id=True)
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Luis", "Razón", enterado=True)
        otra = ap.identidad(ap.en_uso(con))
    at = _boton(at, "Ponerla en uso").click().run()
    with almacen.conexion() as con:
        assert ap.identidad(ap.en_uso(con)) == otra
    assert not at.exception and "La versión en uso cambió desde otra página" in _avisos(at)
    _campo(at, "ap_nota_volver").input("Ahora sí se miró.")                          # el camino normal sigue igual
    at = _boton(at, "Ponerla en uso").click().run()
    with almacen.conexion() as con:
        assert not at.exception and ap.en_uso(con) is None


def test_volver_no_retira_lo_que_otra_persona_aprueba_en_ese_instante(pagina, monkeypatch):
    """Ana ya pulsó para volver al modelo inicial. Antes de que le toque el turno, Luis pone en uso otra versión, que ella no vio."""
    at = pagina("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón", enterado=True)
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_volver").input("Vuelve el inicial.")
    exigir, de_luis = ap._exigir, []

    def mientras_tanto(*args):
        monkeypatch.setattr(ap, "_exigir", exigir)
        _otra_version_1(solo_el_id=True)
        with almacen.conexion() as con:
            ap.aprobar(con, 1, "Luis", "Razón", enterado=True)
            de_luis.append(ap.identidad(ap.en_uso(con)))
        return exigir(*args)
    monkeypatch.setattr(ap, "_exigir", mientras_tanto)
    at = _boton(at, "Ponerla en uso").click().run()
    assert not at.exception and "La versión en uso cambió mientras se elegía" in _avisos(at)
    with almacen.conexion() as con:
        assert ap.identidad(ap.en_uso(con)) == de_luis[0]
        with pytest.raises(ap.ErrorAprendizaje, match="cambió mientras se elegía"):
            ap.volver(con, 0, "Ana", "Razón", desde=ap.identidad(None))              # en la pantalla estaba el modelo inicial
        ap.volver(con, 0, "Ana", "Ahora sí se miró", desde=de_luis[0])
        assert ap.en_uso(con) is None


def test_la_tecla_intro_no_decide_nada(pagina):
    """En la decisión de una versión, en la vuelta atrás y al validar, la tecla Intro no envía el formulario."""
    at = pagina("candidata")
    formularios = _formularios(_pestana(at))
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
        ide = almacen.identificados(con, practica=True)
        almacen.volver_a_pendiente(con, int(ide.id.iloc[0]), "Ana")
    at = at.run()
    formularios |= _formularios(_pestana(at)) | _formularios(_pestana(at, "2 · Validar"))
    assert {n.rsplit("_", 1)[0] for n in formularios} == {"ap_decision_1", "ap_volver", "va_conf", "va_no"}
    assert not any(formularios.values())


@pytest.mark.parametrize("contenido", [b"", b"[]", b"{}", b"\xff\xfe"])
def test_si_la_ficha_del_modelo_inicial_no_se_lee_la_pagina_sigue(pagina, contenido):
    at = pagina("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
    rutas.ruta_modelo_demo().with_suffix(".ficha.json").write_bytes(contenido)
    at = at.run()
    assert not at.exception and _boton(at, "Ponerla en uso") and _cifra(at, "Historias que enseñan") == "55"


def test_no_se_vuelve_a_un_modelo_inicial_que_no_abre(pagina):
    at = pagina("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
    rutas.ruta_modelo_demo().write_bytes(b"x")
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_volver").input("Se revisa.")
    at = _boton(at, "Ponerla en uso").click().run()
    with almacen.conexion() as con:
        assert ap.en_uso(con)["version"] == 1
    assert not at.exception and _pestana(at).error and "en uso otra vez" not in _avisos(at)


@pytest.mark.parametrize("contenido", [b"[]", b"{}", b"", b"\xff\xfe"])
def test_una_ficha_dañada_del_segundo_modelo_no_corta_la_deteccion(etapa, contenido):
    etapa("inicial")
    anexo02_texto.ruta_companero(rutas.ruta_modelo_demo()).with_suffix(".ficha.json").write_bytes(contenido)
    det = detector.cargar(rutas.ruta_modelo_demo())
    assert det.anexo02 is None and any("Id. de Evento" in a for a in det.avisos)


@pytest.mark.parametrize("todo", [False, True])
def test_si_otro_programa_tiene_abierto_un_archivo_se_dice_que_queda(pagina, monkeypatch, todo):
    at = pagina("candidata")
    borrar = Path.unlink

    def abierto(self, *args, **kw):
        if self.name == "version_001.joblib":
            raise PermissionError(13, "The process cannot access the file")
        return borrar(self, *args, **kw)
    monkeypatch.setattr(Path, "unlink", abierto)
    if todo:
        at = next(b for b in at.sidebar.button if b.label.startswith("Borrar todo lo cargado")).click().run()
    else:
        at = _pestana(at).checkbox(key="ap_seguro").check().run()
        at = _boton(at, "Empezar de nuevo").click().run()
    with almacen.conexion() as con:
        assert ap.versiones(con).empty and [p.name for p in rutas.dir_versiones().iterdir()] == ["version_001.joblib"]
    assert not at.exception and "salvo 1 archivo de la carpeta “versiones”" in " ".join(e.value for e in at.error)


def test_si_la_base_esta_ocupada_la_pagina_lo_dice_y_no_cambia_nada(pagina, monkeypatch):
    at = pagina("candidata")
    with almacen.conexion() as con:
        i = int(almacen.identificados(con, practica=True).id.iloc[0])
        almacen.volver_a_pendiente(con, i, "Ana")
    at = at.run()
    monkeypatch.setattr(almacen, "ESPERA", 0.1)
    otra = sqlite3.connect(almacen.ruta_base())
    lee = otra.execute("SELECT texto FROM epicrisis")
    lee.fetchone()                                                                 # otra conexión sigue leyendo
    at = next(b for b in at.sidebar.button if b.label.startswith("Borrar todo lo cargado")).click().run()
    assert not at.exception and "no se cambió nada" in " ".join(e.value for e in at.error)
    at = next(b for b in _pestana(at, "2 · Validar").button if b.label == "Confirmar").click().run()
    assert not at.exception and "no se cambió nada" in " ".join(e.value for e in _pestana(at, "2 · Validar").error)
    with pytest.raises(almacen.BaseOcupada, match="no se pudo reescribir el archivo"):
        almacen.compactar()
    lee.close()
    otra.close()
    with almacen.conexion() as con:
        assert len(ap.versiones(con)) == 1 and con.execute("SELECT COUNT(*) FROM epicrisis").fetchone()[0] == 60
        assert almacen.identificados(con, practica=True).set_index("id").estado[i] == "pendiente"
    assert ap.reiniciar(todo=True)[:2] == (1, 60)


def test_con_la_base_ocupada_cada_boton_que_escribe_lo_dice(pagina, monkeypatch):
    at = pagina("candidata")
    with almacen.conexion() as con:
        almacen.cargar_historial_demo(con, *modelo_demo.historial_demo(date.today()))
        planes = almacen.planes(con)
    monkeypatch.setattr(almacen, "ESPERA", 0.1)
    casos = [("2 · Validar", "Volver a pendiente", lambda: at.radio(key="va_vista").set_value("Confirmados").run()),
             ("2 · Validar", "Agregar a la lista", lambda: next(s for s in at.selectbox if str(s.key).startswith("va_add_ev_")).select(202).run()),
             ("4 · Gestionar", "Guardar el avance", lambda: at.selectbox(key="pl_sel").set_value(int(planes[planes.estado != "gestionado"].id.iloc[0])).run()),
             ("4 · Gestionar", "Reabrir el plan", lambda: at.selectbox(key="pl_sel").set_value(int(planes[planes.estado == "gestionado"].id.iloc[0])).run())]
    for pestana, boton, preparar in casos:
        at = at.run()
        at = preparar()
        otra = sqlite3.connect(almacen.ruta_base())
        lee = otra.execute("SELECT texto FROM epicrisis")
        lee.fetchone()                                                             # otra conexión sigue leyendo
        at = next(b for b in _pestana(at, pestana).button if b.label.startswith(boton)).click().run()
        lee.close()
        otra.close()
        assert not at.exception and "no se cambió nada" in " ".join(e.value for e in _pestana(at, pestana).error), boton


def test_si_no_se_pueden_guardar_los_archivos_de_la_version_se_dice(etapa, monkeypatch):
    etapa("decidida")
    guardar = ap.entrenar

    def sin_permiso(*args, **kw):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(ap, "entrenar", sin_permiso)
    with pytest.raises(ap.ErrorAprendizaje, match="El modelo en uso no cambió"):
        ap.entrenar_candidata("Ana")
    with almacen.conexion() as con:
        assert ap.versiones(con).empty
    monkeypatch.setattr(ap, "entrenar", guardar)
    leer = pd.read_sql_query
    monkeypatch.setattr(ap.pd, "read_sql_query", lambda *args, **kw: leer("SELECT * FROM no_existe", args[1]))
    with pytest.raises(pd.errors.DatabaseError, match="no_existe"):                # una falla de la base no se anuncia como de archivos
        ap.entrenar_candidata("Ana")
    monkeypatch.setattr(ap.pd, "read_sql_query", leer)
    assert ap.entrenar_candidata("Ana") == 1                                       # y después se puede entrenar


def test_la_pagina_exige_declarar_que_una_medida_empeora(pagina):
    at = pagina("candidata")
    with almacen.conexion() as con:
        c = json.loads(ap.candidata(con)["comparacion"])
        c["medidas"]["sensibilidad"]["lectura"] = "empeora"
        con.execute("UPDATE versiones_modelo SET comparacion = ?", (json.dumps(c),))
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    _campo(at, "ap_nota_1").input("Se acepta.")
    at = _boton(at, "Aprobar y poner en uso").click().run()
    with almacen.conexion() as con:
        assert "Empeora: Sensibilidad. Para aprobarla" in _avisos(at) and ap.en_uso(con) is None
    next(c for c in _pestana(at).checkbox if c.label.startswith("Se conoce este resultado")).check()
    at = _boton(at, "Aprobar y poner en uso").click().run()
    with almacen.conexion() as con:
        assert not at.exception and ap.en_uso(con)["version"] == 1


def test_la_pagina_avisa_si_las_decisiones_cambiaron_despues_de_entrenar(pagina):
    at = pagina("candidata")
    assert "Después de entrenarla" not in _avisos(at)
    with almacen.conexion() as con:
        ide = almacen.identificados(con, practica=True)
        reabierta, borrada = ide[ide.estado == "confirmado"].drop_duplicates("id_epicrisis").iloc[:2].itertuples()
        almacen.volver_a_pendiente(con, reabierta.id, "Ana")
        con.execute("DELETE FROM epicrisis WHERE id_epicrisis = ?", (borrada.id_epicrisis,))
        assert ap.desactualizadas(con, 1) == 2
    assert "Después de entrenarla, 2 historias de las que aprendió cambiaron de decisión" in _avisos(at.run())


def test_la_pagina_no_deja_aprobar_con_una_comparacion_que_ya_no_sirve(pagina):
    at = pagina("candidata")
    with almacen.conexion() as con:
        con.execute("UPDATE versiones_modelo SET origen = 7")
    at = at.run()
    assert not at.exception and _boton(at, "Aprobar y poner en uso").disabled and not _boton(at, "Rechazar").disabled
    assert "Se comparó con la versión 7, pero ahora está en uso el modelo inicial" in _avisos(at)


def test_la_declaracion_en_la_pagina_vale_para_las_historias_que_se_miraban(pagina):
    def casilla(at, texto):
        return next(c for c in _pestana(at).checkbox if c.label.startswith(texto))

    at = pagina("decidida")
    with almacen.conexion() as con:
        _historia(con, "CARGADA-1", [(202, "sí", None)], origen="usuario")
    at = at.run()
    assert _cifra(at, "Historias que enseñan") == "55"                            # sin la declaración no cuenta
    at = casilla(at, "Incluir 1 historia cargada").check().run()
    assert _cifra(at, "Historias que enseñan") == "56"
    with almacen.conexion() as con:
        _historia(con, "CARGADA-2", [(202, "sí", None)], origen="usuario")        # otra persona carga una más
    at = _boton(at, "Entrenar la versión").click().run()
    assert not at.exception and "se vuelve a marcar la casilla" in _avisos(at) and not casilla(at, "Incluir 2 historias").value
    with almacen.conexion() as con:
        assert ap.candidata(con) is None
    at = _boton(casilla(at, "Incluir 2 historias").check().run(), "Entrenar la versión").click().run()
    with almacen.conexion() as con:
        assert ap.candidata(con)["n_usuarios"] == 2
        assert "cargadas por usuarios y declaradas inventadas: 2" in ap.decisiones_de_versiones(con).nota.iloc[0]
    assert not at.exception and not casilla(at, "Incluir 2 historias").value       # para la versión siguiente se declara otra vez


def test_si_la_version_en_uso_no_se_abre_la_pagina_avisa_y_deja_volver(pagina, etapa):
    at = pagina("candidata")
    at = at.sidebar.text_input(key="revisor").input("Ana").run()
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
    ruta = rutas.dir_versiones() / "version_001.joblib"
    ruta.write_bytes(ruta.read_bytes() + b"x")
    at = at.run()
    assert not at.exception and "no se puede abrir" in _avisos(at)
    assert "no se puede abrir" in " ".join(e.value for e in at.sidebar.error)
    _campo(at, "ap_nota_volver").input("El archivo cambió.")
    at = _boton(at, "Ponerla en uso").click().run()
    assert not at.exception and "Modelo inicial en uso otra vez" in _avisos(at)


def test_borrar_todo_tambien_borra_las_versiones(pagina):
    at = pagina("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
    at = next(b for b in at.sidebar.button if b.label.startswith("Borrar todo lo cargado")).click().run()
    assert any("60 historias clínicas y 0 eventos; también 1 versión aprendida" in x.value for x in at.info)
    with almacen.conexion() as con:
        assert not at.exception and ap.versiones(con).empty
        assert con.execute("SELECT COUNT(*) FROM ejemplos_version").fetchone()[0] == 0
    assert not list(rutas.dir_versiones().iterdir())


def test_cada_aviso_sale_en_su_pestana(pagina):
    at = pagina("inicial")
    at.session_state["aviso_gestionar"] = ("success", "Avance guardado.")
    at = at.run()
    assert "Avance guardado." in _avisos(at, "4 · Gestionar") and "Avance guardado." not in _avisos(at, "2 · Validar")


# ---------------------------------------------------------------- la demostración y la presentación
def test_demostracion_igual_en_cualquier_computadora(etapa, monkeypatch):
    """El modelo usa el largo del texto. Con el archivo escrito como en Windows o como en Linux, los puntajes son los mismos,
    y los dos casos de la presentación que están en la demostración dan 0.481 y 0.996."""
    etapa("inicial")
    original = pd.read_csv
    puntajes = []
    for salto in ("\r\n", "\n"):
        def leer(*args, _salto=salto, **kw):
            t = original(*args, **kw)
            t["texto"] = t.texto.str.replace("\r\n", "\n", regex=False).str.replace("\n", _salto, regex=False)
            return t
        monkeypatch.setattr(modelo_demo.pd, "read_csv", leer)
        eps = [contrato.desde_fila(f) for f in modelo_demo.tabla_demo().to_dict("records")]
        monkeypatch.setattr(modelo_demo.pd, "read_csv", original)
        dets, errores = detector.detectar(ap.detector_en_uso(), eps)
        assert not errores
        puntajes.append({d.id_epicrisis: d.probabilidad for d in dets})
    assert puntajes[0] == puntajes[1]
    assert abs(puntajes[0]["DEMO-02"] - 0.481) < 0.001 and abs(puntajes[0]["DEMO-08"] - 0.996) < 0.001


def test_un_ejemplo_detectado_solo_dice_su_puntaje_en_la_demostracion(pagina):
    """En “1 · Identificar” las variables salen del texto y DEMO-02 da 0.465. La página dice que en la demostración da 0.481. Si
    cambian el texto, los códigos o su versión, ya no es el ejemplo."""
    at = pagina("inicial").selectbox(key="ejemplo_sel").select("DEMO-02").run()
    texto = at.text_area(key="f_texto").value.replace("\r\n", "\n")                  # como lo puede devolver el navegador
    codigos = at.text_input(key="f_codigos").value
    for agregado, otro_codigo, version, origen in (("", "", 10, "demo"), ("\nCaída desde la cama el día 3.", "", 10, "usuario"),
                                                   ("", "; W06", 10, "usuario"), ("", "", 9, "usuario"), ("", "", 10, "demo")):
        at.text_area(key="f_texto").set_value(texto + agregado)
        at.text_input(key="f_codigos").set_value(codigos + otro_codigo)
        at.radio(key="f_version").set_value(version)
        at.checkbox(key="f_reemplazar").check()
        at = next(b for b in at.button if b.label == "Detectar").click().run()
        puntaje = next(m.value for m in at.metric if m.label == "Probabilidad")
        nota = [c.value for c in at.caption if c.value.startswith("Al cargar la demostración, este ejemplo da")]
        assert not at.exception and (puntaje == "0.465" and "da 0.481," in nota[0] if origen == "demo" else not nota)
        with almacen.conexion() as con:
            assert almacen.origen_de(con, "DEMO-02") == origen
