# -*- coding: utf-8 -*-
"""Pruebas del aprendizaje por tandas (aprendizaje.py, practica.py y vista_aprendizaje.py): qué decisiones enseñan, cómo se
compara una versión candidata, quién la aprueba y cómo se vuelve atrás. Solo historias inventadas."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_score, recall_score
from streamlit.testing.v1 import AppTest

from prototipo import almacen, aprendizaje as ap, contrato, detector, diseno, lote, modelo_demo, practica, revision, rutas
from prototipo.entrenar_local import entrenar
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
        carga = ap.cargar_practica(ap.detector_en_uso())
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
        shutil.copytree(etapas[0] / nombre, destino)
        monkeypatch.setenv("PROTOTIPO_DATOS", str(destino))
        return destino
    return ir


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


def test_la_simulacion_acierta_y_no_toca_lo_que_decidio_una_persona(etapa):
    etapa("cargada")
    etiquetas = {k: ids for k, (_, ids, _) in practica.tanda(1).items()}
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
    otras = d.drop(index=una.id_epicrisis)
    assert all(f.id_ev == ";".join(str(i) for i in sorted(etiquetas[i_])) for i_, f in otras.iterrows()) and otras.simulada.all()


# ---------------------------------------------------------------- qué decisiones enseñan
CASOS = {
    "confirmado": ([(202, "sí", None)], 1, "202", ""),
    "confirmado con otro Id.": ([(202, "sí", 206)], 1, "206", ""),
    "sin daño": ([(202, "no", SIN["sin_dano"])], 0, "", ""),
    "presente al ingreso": ([(202, "no", SIN["C1"])], 0, "", ""),
    "daño buscado": ([(202, "no", SIN["D3"])], 0, "", ""),
    "el sistema se equivocó": ([(None, "no", revision.MOTIVO_OTRO_EVENTO)], 0, "", ""),
    "uno sí y otro no": ([(202, "sí", None), (602, "no", SIN["C1"])], 1, "202", ""),
    "uno sí y otro ya notificado": ([(602, "sí", None), (202, "no", revision.MOTIVO_NOTIFICADO)], 1, "202;602", ""),
    "falta decidir uno": ([(202, "sí", None), (602, None, None)], None, None, "Le falta decidir"),
    "vínculo posible": ([(202, "no", SIN["C2"])], None, None, "Vínculo posible"),
    "vínculo posible y otro no": ([(202, "no", SIN["C2"]), (602, "no", SIN["C1"])], None, None, "Vínculo posible"),
    "ya notificado": ([(202, "no", revision.MOTIVO_NOTIFICADO)], None, None, "Ya estaba notificado"),
    "otro motivo": ([(202, "no", "Otro")], None, None, "Motivo “Otro”"),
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
    no_ensenan = {SIN["C2"], revision.MOTIVO_NOTIFICADO, "Otro"}
    assert set(MOTIVOS_NO) == ap.SIN_EVENTO | no_ensenan and not ap.SIN_EVENTO & no_ensenan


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


def test_las_historias_de_un_usuario_solo_ensenan_si_se_confirma_que_son_inventadas():
    with almacen.conexion() as con:
        _historia(con, "PROPIA", [(202, "sí", None)])
        _historia(con, "CARGADA", [(202, "sí", None)], origen="csv")
        assert ap.ejemplos(con).id_epicrisis.tolist() == ["PROPIA"]
        assert set(ap.ejemplos(con, incluir_usuarios=True).id_epicrisis) == {"PROPIA", "CARGADA"}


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
    assert f["n_decisiones"] == f["n_nuevas"] == f["n_simuladas"] == len(ejemplos) == c["acuerdo"]["n"] and f["n_usuarios"] == 0
    assert c["n"] == 400 and c["con_evento"] == r.y.sum() and 0 <= c["acuerdo"]["nueva"] <= len(ejemplos)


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


def test_hace_falta_un_minimo_de_decisiones_y_decidir_la_candidata_anterior(etapa):
    with almacen.conexion() as con:
        for i in range(ap.MIN_NUEVAS - 1):
            _historia(con, f"H-{i}", [(202, "sí", None)])
    with pytest.raises(ap.ErrorAprendizaje, match="Hay 9 decisiones nuevas y se necesitan 10"):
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
@pytest.mark.parametrize("responsable, nota, dice", [("", "Razón", "nombre"), ("Ana", " ", "razón"), (ap.SIMULACION, "Razón", "persona")])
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
    r = ap.cargar_practica(en_uso)                                                # la tanda siguiente la procesa la versión 1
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
    assert ap.reiniciar() == (1, 120)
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
    ruta.write_bytes(ruta.read_bytes() + b"x")
    ficha = json.loads(ruta.with_suffix(".ficha.json").read_text(encoding="utf-8"))
    ficha["sha256"] = hashlib.sha256(ruta.read_bytes()).hexdigest()
    ruta.with_suffix(".ficha.json").write_text(json.dumps(ficha), encoding="utf-8")       # quien cambia el modelo cambia la ficha
    with almacen.conexion() as con:
        with pytest.raises(detector.ErrorModelo, match="no coincide"):
            ap.aprobar(con, 1, "Ana", "Razón")
        assert ap.en_uso(con) is None
        con.execute("UPDATE versiones_modelo SET estado = 'vigente'")
    with pytest.raises(detector.ErrorModelo, match="no coincide"):                        # no cambia de modelo en silencio
        ap.detector_en_uso()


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


def test_recorrido_completo_en_la_pagina(pagina):
    at = pagina("inicial")
    assert not at.exception and _boton(at, "Entrenar la versión").disabled
    at = _boton(at, "Cargar la tanda 1 (60 historias)").click().run()
    assert "Tanda 1 de práctica" in _avisos(at) and _boton(at, "Entrenar la versión").disabled
    at = _boton(at, "Simular las").click().run()
    assert "No las tomó una persona" in _avisos(at)
    at = _boton(at, "Entrenar la versión").click().run()
    assert not at.exception and "Versión 1 entrenada" in _avisos(at)
    at = _boton(at, "Aprobar y poner en uso").click().run()
    assert "una nota con la razón" in _avisos(at)
    next(x for x in _pestana(at).text_input if x.key == "ap_nota").input("Marca menos por error.")
    at = _boton(at, "Aprobar y poner en uso").click().run()
    assert not at.exception and "Versión 1 en uso" in _avisos(at)
    lateral = " ".join(e.proto.body for e in at.sidebar.get("html"))
    assert "versión\u00a01" in lateral and "Sin valor clínico" in lateral
    cifras = {m.label: m.value for m in _pestana(at).metric}
    assert int(cifras["Historias que enseñan"]) > 0 and cifras["De ellas, nuevas"] == "0"


def test_si_la_version_en_uso_no_se_abre_la_pagina_avisa_y_deja_volver(pagina, etapa):
    at = pagina("candidata")
    with almacen.conexion() as con:
        ap.aprobar(con, 1, "Ana", "Razón")
    ruta = rutas.dir_versiones() / "version_001.joblib"
    ruta.write_bytes(ruta.read_bytes() + b"x")
    at = at.run()
    assert not at.exception and "no se puede abrir" in _avisos(at)
    assert "no se puede abrir" in " ".join(e.value for e in at.sidebar.error)
    next(x for x in _pestana(at).text_input if x.key == "ap_nota_volver").input("El archivo cambió.")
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
