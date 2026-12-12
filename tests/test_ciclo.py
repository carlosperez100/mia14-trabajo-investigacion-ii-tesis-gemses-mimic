# -*- coding: utf-8 -*-
"""Pruebas del ciclo completo: generador en español, modelo del Id. de Evento, validación, planes de acción,
verificación por trimestre, proyección e interoperabilidad (FHIR y base de datos). Solo datos inventados."""
import io
import json
import shutil
import sqlite3

import numpy as np
import pandas as pd
import pytest

from prototipo import almacen, anexo02_texto, catalogo, ciclo, contrato, detector, interoperabilidad, modelo_demo, rutas
from prototipo.entrenar_local import entrenar


@pytest.fixture(scope="module")
def modelos_entrenados(tmp_path_factory):
    d = modelo_demo.generar_epicrisis(n=240, semilla=11)
    ruta = tmp_path_factory.mktemp("modelo") / "modelo_demo.joblib"
    ficha = entrenar(d.drop(columns=["y", "id_ev"]), d.y.values, ruta, "demostracion", {"datos": "prueba"}, idioma="español")
    anexo02_texto.entrenar(d.text, d.id_ev, anexo02_texto.ruta_companero(ruta), ficha["sha256"], idioma="español")
    return ruta, ficha["sha256"]


def _copiar_modelos(origen, destino):
    """Copia el modelo, su ficha, el modelo del Id. de Evento y su ficha a otra ruta."""
    for a, b in ((origen, destino), (anexo02_texto.ruta_companero(origen), anexo02_texto.ruta_companero(destino))):
        for x, y in ((a, b), (a.with_suffix(".ficha.json"), b.with_suffix(".ficha.json"))):
            if x.exists():
                shutil.copy(x, y)


@pytest.fixture
def modelos(modelos_entrenados):
    """El modelo de demostración en la carpeta de datos de la prueba, con su modelo del Id. de Evento al lado."""
    ruta, huella = modelos_entrenados
    _copiar_modelos(ruta, rutas.ruta_modelo_demo())
    return rutas.ruta_modelo_demo(), huella


# ---------------------------------------------------------------- generador
def test_generador_en_espanol_con_id_del_anexo02():
    d = modelo_demo.generar_epicrisis(n=200, semilla=3)
    assert d.text.str.startswith("Historia clínica inventada para demostración. No corresponde a ningún paciente real.").all()
    for ingles in ("Discharge", "Hospital Course", "Chief Complaint", "Service:", "History of Present Illness"):
        assert not d.text.str.contains(ingles, regex=False).any()
    assert ((d.y == 1) == (d.id_ev != "")).all()                     # cada historia con evento lleva su Id.
    ids = {int(x) for v in d.id_ev for x in v.split(";") if x}
    assert ids <= set(catalogo.eventos().index)                       # todos existen en el Anexo N.° 02
    assert {e for e, _ in modelo_demo.EVENTOS} <= set(catalogo.eventos().index)
    assert set(d.destino_alta) <= set(modelo_demo.DESTINOS) and set(d.seguro) <= set(modelo_demo.SEGUROS)
    quir = dict(zip(d.servicio, d.servicio_quirurgico))
    assert all(quir[s] == 1 for s in d[d.id_ev.str.contains("604")].servicio)   # la ISQ solo en servicios quirúrgicos


def test_ejemplos_en_espanol_y_con_las_categorias_nuevas():
    t = modelo_demo.tabla_demo()
    assert len(t) == 10 and t.texto.str.startswith("Historia clínica inventada").all()
    assert set(t.destino_alta) - {""} <= set(modelo_demo.DESTINOS)
    assert set(t.procedencia) - {""} <= set(modelo_demo.PROCEDENCIAS)


# ---------------------------------------------------------------- modelo del Id. de Evento
def test_detector_propone_el_id_de_evento(modelos):
    ruta, huella = modelos
    det = detector.cargar(ruta, huella)
    assert det.anexo02 is not None and det.idioma == "español"
    d = modelo_demo.generar_epicrisis(n=60, semilla=21)
    eps = [contrato.Epicrisis(f"P-{i}", f["text"], {k: f[k] for k in contrato.VARIABLES if pd.notna(f[k])})
           for i, f in enumerate(d.to_dict("records"))]
    dets, err = detector.detectar(det, eps)
    assert not err
    for x, f in zip(dets, d.to_dict("records")):
        if not x.marca:
            assert x.eventos_anexo02 == []                             # solo en las marcadas
        for e in x.eventos_anexo02:
            assert e["probabilidad"] >= 0.5 and e["id_ev"] in det.anexo02.clases
    aciertos = [x.eventos_anexo02[0]["id_ev"] in {int(i) for i in f["id_ev"].split(";")}
                for x, f in zip(dets, d.to_dict("records")) if x.eventos_anexo02 and f["id_ev"]]
    assert np.mean(aciertos) > 0.8                                     # plantilla del entrenamiento: no mide desempeño
    assert "eventos_anexo02" in contrato.tabla_salida(dets).columns and contrato.VERSION == "1.1"


def test_modelo_anexo02_no_se_abre_si_no_coinciden_las_huellas(modelos, tmp_path):
    ruta, huella = modelos
    comp = anexo02_texto.ruta_companero(ruta)
    with pytest.raises(anexo02_texto.ErrorAnexo02):
        anexo02_texto.cargar(comp, "0" * 64)                            # acompaña a otro modelo
    otra = tmp_path / comp.name
    shutil.copy(comp, otra)
    shutil.copy(comp.with_suffix(".ficha.json"), otra.with_suffix(".ficha.json"))
    with open(otra, "ab") as f:
        f.write(b"x")                                                  # archivo alterado
    with pytest.raises(anexo02_texto.ErrorAnexo02):
        anexo02_texto.cargar(otra, huella)


def test_sin_modelo_anexo02_el_detector_sigue_y_avisa(modelos, tmp_path):
    ruta, huella = modelos
    solo = tmp_path / "modelo_demo.joblib"
    shutil.copy(ruta, solo)
    shutil.copy(ruta.with_suffix(".ficha.json"), solo.with_suffix(".ficha.json"))
    det = detector.cargar(solo, huella)
    assert det.anexo02 is None and any("Id. de Evento" in a for a in det.avisos)


def test_el_modelo_del_id_no_se_abre_junto_a_otro_modelo(modelos, tmp_path):
    """Fuera de la carpeta del modelo de demostración, el compañero no se abre aunque la ficha diga “demostracion”:
    su ficha la escribe quien deja el archivo, y la huella del modelo principal no lo cubre."""
    ruta, huella = modelos
    otro = tmp_path / "modelo_local.joblib"
    _copiar_modelos(ruta, otro)
    assert anexo02_texto.ruta_companero(otro).exists()
    det = detector.cargar(otro, huella)
    assert det.anexo02 is None


# ---------------------------------------------------------------- validación en el almacén
def _det(id_ep, marca=True, prop=((202, 0.9),), codigos=()):
    return contrato.Deteccion(id_ep, 0.9 if marca else 0.1, marca, True, contrato.cola(marca, True), list(codigos), 0.5,
                              "a" * 64, "demostracion", eventos_anexo02=[{"id_ev": i, "probabilidad": p} for i, p in prop])


def _ep(id_ep):
    return contrato.Epicrisis(id_ep, "x" * 120, {"servicio": "MEDICINA"})


def test_validacion_confirmar_no_confirmar_y_reabrir(tmp_path):
    db = tmp_path / "v.sqlite"
    with almacen.conexion(db) as con:
        almacen.guardar_lote(con, [_ep("A"), _ep("B"), _ep("C")],
                             [_det("A"), _det("B", prop=()), _det("C", marca=False, prop=())], "usuario")
        ide = almacen.identificados(con)
        assert sorted(ide.id_epicrisis) == ["A", "B"]                  # C no está marcada y no trae códigos
        assert ide.set_index("id_epicrisis").id_ev.isna().to_dict() == {"A": False, "B": True}   # B: por tipificar
        a = int(ide[ide.id_epicrisis == "A"].id.iloc[0])
        b = int(ide[ide.id_epicrisis == "B"].id.iloc[0])
        with pytest.raises(ValueError):
            almacen.confirmar(con, a, 202, "Hospitalización", "", "2026-12-01", "R")       # falta el servicio
        almacen.confirmar(con, a, 206, "Hospitalización", "MEDICINA", "2026-12-01", "R")    # corrige el evento
        ev = almacen.eventos(con)
        assert len(ev) == 1 and int(ev.id_ev.iloc[0]) == 206 and ev.origen.iloc[0] == "validacion"
        with pytest.raises(ValueError):
            almacen.no_confirmar(con, b, "", "R")                     # el motivo es obligatorio
        with pytest.raises(ValueError):
            almacen.no_confirmar(con, b, "Otro", "R", "")              # “Otro” exige la nota
        almacen.no_confirmar(con, b, "Otro", "R", "solo antecedente")
        almacen.confirmar(con, a, 202, "Hospitalización", "MEDICINA", "2026-12-02", "R")    # reconfirmar no duplica
        assert len(almacen.eventos(con)) == 1
        almacen.volver_a_pendiente(con, a, "R")
        assert almacen.eventos(con).empty
        almacen.guardar_lote(con, [_ep("B")], [_det("B", prop=((202, 0.8),))], "usuario", reemplazar=True)
        assert len(almacen.identificados(con)) == 2 and len(almacen.identificados(con, ["no_confirmado"])) == 0
        n = almacen.agregar_identificado(con, "A", 2017, "R")
        assert almacen.identificados(con).set_index("id").loc[n, "fuente"] == "revisor"
        acciones = set(almacen.bitacora(con).accion)
        assert {"evento_confirmado", "evento_no_confirmado", "validacion_reabierta", "evento_agregado"} <= acciones


def test_codigo_cie_de_evento_tambien_identifica(tmp_path):
    with almacen.conexion(tmp_path / "c.sqlite") as con:
        cod = [{"codigo": "X", "es_evento": True, "motivo": "", "id_ev_sugerido": 7021}]
        almacen.guardar_lote(con, [_ep("A")], [_det("A", marca=False, prop=(), codigos=cod)], "usuario")
        ide = almacen.identificados(con)
        assert ide.id_ev.tolist() == [7021] and ide.fuente.tolist() == ["cie"]


def test_migracion_de_una_base_del_contrato_1_0(tmp_path):
    db = tmp_path / "vieja.sqlite"
    con = sqlite3.connect(db)
    con.executescript(almacen.ESQUEMA.split("CREATE TABLE IF NOT EXISTS identificados")[0].replace(
        "    fecha_hora       TEXT NOT NULL\n);", "    fecha_hora       TEXT NOT NULL\n);", 1))
    con.execute("INSERT INTO epicrisis VALUES ('A', 'x', '{}', '[]', 10, 'usuario', '2026-01-01')")
    con.execute("""INSERT INTO detecciones (id_epicrisis, probabilidad, marca, sin_codigo, cola, codigos_evento, corte,
                   modelo_sha256, modelo_tipo, version_contrato, fecha_hora) VALUES ('A', 0.7, 1, 1, 'c', '[]', 0.5, 'h', 't', '1.0', 'f')""")
    con.commit()
    con.close()
    with almacen.conexion(db) as c:
        t = almacen.detecciones(c)
        assert t.eventos_anexo02.tolist() == [[]]


# ---------------------------------------------------------------- planes de acción
def test_plazos_de_la_directiva():
    assert ciclo.limite_plan("2026-12-11") == pd.Timestamp("2026-12-25").date()      # viernes + 10 días hábiles
    assert ciclo.limite_plan("2026-12-12") == pd.Timestamp("2026-12-25").date()      # sábado: el lunes 14 es el día 1
    assert ciclo.limite_plan("2026-12-13") == pd.Timestamp("2026-12-25").date()      # domingo: igual
    assert ciclo.limite_plan("2027-01-30") == pd.Timestamp("2027-02-12").date()      # caso de la auditoría
    assert [ciclo.limite_ejecucion("2026-01-31", n).isoformat() for n in ("I", "II", "III")] == \
        ["2026-03-31", "2026-04-30", "2026-05-31"]
    base = {"estado": "en_ejecucion", "limite_ejecucion": "2026-12-20"}
    assert ciclo.semaforo(base, "2026-12-21") == "Vencido"
    assert ciclo.semaforo(base, "2026-12-10") == "Por vencer"
    assert ciclo.semaforo(base, "2026-11-01") == "En plazo"
    assert ciclo.semaforo(base | {"estado": "gestionado"}, "2027-12-01") == "Gestionado"


def test_plan_exige_actividades_completas_y_sustento_al_cerrar(tmp_path):
    with almacen.conexion(tmp_path / "p.sqlite") as con:
        plan = {"id_ev": 202, "proceso": "Hospitalización", "nivel": "I", "fecha_corte": "2026-12-01",
                "fecha_plan": "2026-12-02", "limite_plan": "2026-12-15", "limite_ejecucion": "2027-02-02", "revisor": "R"}
        with pytest.raises(ValueError):
            almacen.guardar_plan(con, plan, [{"que": "Capacitar", "quien": "", "fin": "2027-01-10"}])
        n = almacen.guardar_plan(con, plan, [{"que": "Capacitar", "quien": "Jefatura", "fin": "2027-01-10"}])
        a = int(almacen.actividades(con, n).id.iloc[0])
        almacen.avance_actividad(con, a, 150, "R")
        assert almacen.actividades(con, n).avance.iloc[0] == 100
        with pytest.raises(ValueError):
            almacen.cerrar_plan(con, n, "2027-01-20", " ", "R")
        almacen.cerrar_plan(con, n, "2027-01-20", "Acta del comité", "R")
        assert almacen.planes(con).estado.tolist() == ["gestionado"]          # el plan rechazado no quedó a medias


# ---------------------------------------------------------------- verificar
def _ev(filas):
    return pd.DataFrame(filas, columns=["id_ev", "proceso", "servicio", "fecha"])


def test_persistencia_por_trimestre():
    hoy = "2026-12-11"                                      # trimestre en curso 2026T4; últimos completos 2026T2 y 2026T3
    ev = _ev([(202, "H", "MEDICINA", "2026-05-10"), (202, "H", "MEDICINA", "2026-08-10"),     # persiste
              (206, "H", "MEDICINA", "2026-08-01"),                                            # apareció
              (601, "H", "UCI", "2026-04-15"),                                                 # no reapareció
              (705, "H", "MEDICINA", "2025-10-01"), (705, "H", "MEDICINA", "2026-11-01")])      # en curso no decide
    t, q = ciclo.persistencia(ev, hoy)
    estado = t.set_index("id_ev").estado.to_dict()
    assert estado == {202: "Persiste", 206: "Apareció", 601: "No reapareció", 705: "Sin casos recientes"}
    assert str(q[-1]) == "2026Q3" and t.set_index("id_ev").loc[705, "en_curso"] == 1


def test_verificacion_de_los_planes():
    hoy = pd.Timestamp("2026-12-11")
    planes = pd.DataFrame([
        {"id": 1, "id_ev": 202, "proceso": "H", "servicio": "MEDICINA", "fecha_plan": "2026-03-01", "estado": "gestionado",
         "fecha_cierre": "2026-05-01", "limite_ejecucion": "2026-05-01"},
        {"id": 2, "id_ev": 206, "proceso": "H", "servicio": "MEDICINA", "fecha_plan": "2026-03-01", "estado": "gestionado",
         "fecha_cierre": "2026-05-01", "limite_ejecucion": "2026-05-01"},
        {"id": 3, "id_ev": 601, "proceso": "H", "servicio": None, "fecha_plan": "2026-11-20", "estado": "en_ejecucion",
         "fecha_cierre": None, "limite_ejecucion": "2027-01-20"},
        {"id": 4, "id_ev": 705, "proceso": "H", "servicio": None, "fecha_plan": "2026-06-01", "estado": "en_ejecucion",
         "fecha_cierre": None, "limite_ejecucion": "2026-08-01"},
        {"id": 5, "id_ev": 8018, "proceso": "H", "servicio": None, "fecha_plan": "2026-09-01", "estado": "gestionado",
         "fecha_cierre": "2026-11-01", "limite_ejecucion": "2026-11-01"}])
    ev = _ev([(202, "H", "MEDICINA", "2026-02-20"), (206, "H", "MEDICINA", "2026-02-20"),
              (206, "H", "medicina", "2026-06-15"),                     # reaparece (el servicio se compara sin mayúsculas)
              (202, "H", "CIRUGÍA", "2026-06-15")])                     # otro servicio: no cuenta para el plan 1
    v = ciclo.verificar_planes(planes, ev, hoy).set_index("id").resultado
    assert v[1].startswith("Efectivo") and v[2].startswith("No efectivo") and v[3].startswith("En ejecución")
    assert v[4].startswith("Plazo vencido") and v[5].startswith("En observación")


def test_proyeccion_sin_intervencion():
    idx = pd.period_range("2025-01", "2026-11", freq="M")
    sube = pd.Series(np.round(np.exp(np.linspace(0, 2.2, len(idx)))).astype(int), index=idx)
    r = ciclo.proyectar(sube)
    assert r["suficiente"] and r["tendencia"] == "En aumento" and r["cambio_anual"] > 0.5
    p = {x["horizonte"]: x for x in r["proyecciones"]}
    assert p[3]["esperado"] < p[6]["esperado"] < p[12]["esperado"]
    assert all(x["li"] <= x["esperado"] <= x["ls"] for x in r["proyecciones"])
    plano = pd.Series(4, index=idx)
    assert ciclo.proyectar(plano)["tendencia"] == "Sin cambio claro"
    assert ciclo.proyectar(pd.Series([1, 0, 1], index=idx[:3]))["suficiente"] is False
    ev = _ev([(202, "H", "M", f"2026-{m:02d}-10") for m in range(1, 12)])
    s = ciclo.serie_mensual(ev, "2026-12-11", 24, id_ev=202)
    assert str(s.index[0]) == "2026-01" and str(s.index[-1]) == "2026-11" and s.sum() == 11   # sin el mes en curso


def test_historial_demo_muestra_todos_los_resultados():
    ev, planes = modelo_demo.historial_demo("2026-12-11")
    v = ciclo.verificar_planes(pd.DataFrame([p for p, _ in planes]), ev, "2026-12-11").resultado.str.split(":").str[0]
    assert {"Efectivo", "No efectivo", "En ejecución"} <= set(v)
    assert (pd.Timestamp("2026-12-11") - pd.to_datetime(ev.fecha)).dt.days.between(0, 760).all()


# ---------------------------------------------------------------- interoperabilidad
def test_fhir_ida_y_vuelta():
    t = modelo_demo.tabla_demo()
    eps, inf = interoperabilidad.leer_fhir(json.dumps(interoperabilidad.bundle_desde_tabla(t)))
    assert inf["hospitalizaciones"] == inf["con_texto"] == 10 and inf["con_resumen_alta_loinc"] == 10
    por_id = {e.id_epicrisis: e for e in eps}
    for f in t.to_dict("records"):
        e = por_id[f["id_epicrisis"]]
        assert e.texto == f["texto"] and e.codigos_cie == contrato.leer_codigos(f["codigos_cie"])
        assert e.variables["sexo"] == f["sexo"] and e.variables["edad"] == int(f["edad"])
        assert e.variables["destino_alta"] == f["destino_alta"] and not contrato.validar(e)


def test_fhir_composition_cie9_y_sin_texto():
    b = {"resourceType": "Bundle", "type": "collection", "entry": [
        {"resource": {"resourceType": "Encounter", "id": "E1", "priority": {"coding": [{"code": "EM"}]},
                      "subject": {"reference": "Patient/P1"}}},
        {"resource": {"resourceType": "Encounter", "id": "E2"}},
        {"resource": {"resourceType": "Patient", "id": "P1", "gender": "female"}},
        {"resource": {"resourceType": "Composition", "encounter": {"reference": "Encounter/E1"},
                      "section": [{"title": "Evolución", "text": {"div": "<div>Presentó <b>flebitis</b> en el brazo &amp; "
                                                                        "se retiró la vía periférica sin otra complicación.</div>"}}]}},
        {"resource": {"resourceType": "Condition", "encounter": {"reference": "Encounter/E1"},
                      "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-9-cm", "code": "999.2"}]}}}]}
    eps, inf = interoperabilidad.leer_fhir(json.dumps(b))
    assert inf["sin_texto"] == ["E2"] and len(eps) == 1
    e = eps[0]
    assert "flebitis" in e.texto and "&" in e.texto and "<b>" not in e.texto
    assert e.version_cie == 9 and e.codigos_cie == ["999.2"]
    assert e.variables == {"sexo": "Mujer", "tipo_ingreso": "EMERGENCIA"}
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad):
        interoperabilidad.leer_fhir('{"resourceType": "Patient"}')
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad):
        interoperabilidad.leer_fhir("no es json")


def test_base_de_datos_solo_lectura(tmp_path):
    t = modelo_demo.tabla_demo()
    ruta = interoperabilidad.crear_base_demo(tmp_path / "h.sqlite", t)
    eps = interoperabilidad.leer_base(str(ruta), "SELECT id_epicrisis, texto, edad AS edad FROM historias", limite=3)
    assert len(eps) == 3 and eps[0].texto.startswith("Historia clínica inventada")
    for mala in ("DELETE FROM historias", "SELECT 1; DROP TABLE historias", "UPDATE historias SET texto = ''"):
        with pytest.raises(interoperabilidad.ErrorInteroperabilidad):
            interoperabilidad.leer_base(str(ruta), mala)
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad):
        interoperabilidad.leer_base(str(ruta), "SELECT edad FROM historias")          # faltan id y texto
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad):
        interoperabilidad.leer_base(str(tmp_path / "no_existe.sqlite"), "SELECT * FROM historias")
    assert len(sqlite3.connect(ruta).execute("SELECT * FROM historias").fetchall()) == 10   # la base quedó intacta


def test_exportacion_fhir_adverse_event():
    ev = pd.DataFrame([{"id": 7, "id_epicrisis": "DEMO-01", "id_ev": 202, "proceso": "Hospitalización",
                        "servicio": "TRAUMATOLOGÍA", "fecha": "2026-12-01", "revisor": "R"},
                       {"id": 8, "id_epicrisis": None, "id_ev": 206, "proceso": "Hospitalización",
                        "servicio": "MEDICINA", "fecha": "2026-12-02", "revisor": "demostración"}])
    b = interoperabilidad.bundle_eventos(ev, catalogo.eventos().nombre_oficial.to_dict())
    assert b["resourceType"] == "Bundle" and b["type"] == "collection" and len(b["entry"]) == 2
    r = b["entry"][0]["resource"]
    assert r["resourceType"] == "AdverseEvent" and r["actuality"] == "actual" and r["subject"]["display"]
    assert r["event"]["coding"][0]["code"] == "202" and r["encounter"]["reference"] == "Encounter/DEMO-01"
    assert "encounter" not in b["entry"][1]["resource"]
    assert len({e["fullUrl"] for e in b["entry"]}) == 2 and all(e["fullUrl"].startswith("urn:uuid:") for e in b["entry"])
    json.dumps(b, ensure_ascii=False)                                  # serializable


# ---------------------------------------------------------------- variables tomadas del texto
def test_variables_salen_del_texto_y_lo_que_no_consta_no_se_inventa():
    from prototipo import extraccion
    d = modelo_demo.generar_epicrisis(n=120, semilla=4)
    cats = {"sexo": ["Mujer", "Hombre"], "servicio": sorted(set(d.servicio)), "destino_alta": modelo_demo.DESTINOS}
    for f in d.to_dict("records"):
        r = extraccion.extraer(f["text"], cats)
        assert r["edad"][0] == f["edad"] and r["sexo"][0] == f["sexo"] and r["servicio"][0] == f["servicio"]
        assert r["destino_alta"][0] == f["destino_alta"]
        assert set(r) <= {"edad", "sexo", "servicio", "destino_alta", "servicio_quirurgico"}   # nada que el texto no diga
    t = ("Fecha de ingreso: 02/12/2026\nFecha de alta: 09/12/2026\nSeguro: SIS\nPaciente femenina de 61 años. "
         "Permaneció 14 horas en emergencia. Fue trasladada a la unidad de cuidados intensivos, 3 días en UCI.")
    r = extraccion.extraer(t, {"seguro": modelo_demo.SEGUROS, "sexo": ["Mujer", "Hombre"]})
    assert {k: v for k, (v, _) in r.items()} == {"seguro": "SIS", "sexo": "Mujer", "edad": 61, "estancia_dias": 7.0,
                                                 "horas_emergencia": 14.0, "uci": 1, "dias_uci": 3.0}
    assert extraccion.extraer("No requirió ingreso a UCI.")["uci"][0] == 0
    assert "seguro" not in extraccion.extraer("Seguro: Fondo Mutual", {"seguro": modelo_demo.SEGUROS})  # categoría ajena
    ep = contrato.Epicrisis("X-1", "Varón de 50 años.\n\nDestino al alta: Domicilio.", {"edad": 70})
    ep2, tomadas = extraccion.completar(ep, {"sexo": ["Mujer", "Hombre"], "destino_alta": modelo_demo.DESTINOS})
    assert ep2.variables == {"edad": 70, "sexo": "Hombre", "destino_alta": "DOMICILIO"}   # la fuente manda
    assert set(tomadas) == {"sexo", "destino_alta"}
    filas = {f["Variable"]: f for f in extraccion.resumen(ep.variables, tomadas)}
    assert filas["Edad (años)"]["De dónde sale"] == "Fuente estructurada"
    assert filas["Seguro"]["Valor"] == "No consta" and filas["Seguro"]["De dónde sale"] == "No se considera"


# ---------------------------------------------------------------- hallazgos de la auditoría del 11-12-2026
def test_tablero_sin_id_de_evento_ni_ersp_no_se_cae():
    from prototipo import vistas_ciclo
    vacio = {c: pd.DataFrame(columns=cols) for c, cols in
             (("evp", ["id_ev"]), ("pers", ["id_ev", "estado"]), ("planes", ["id_ev"]), ("verif", ["id_ev", "resultado"]))}
    ide = pd.DataFrame(columns=["id_ev", "id_ev_final", "estado"])
    assert vistas_ciclo._tabla_por_evento(ide, **vacio).empty
    sin_id = pd.DataFrame({"id_ev": [None, None], "id_ev_final": [None, None], "estado": ["pendiente", "no_confirmado"]})
    t = vistas_ciclo._tabla_por_evento(sin_id, **vacio)
    assert len(t) == 1 and t.iloc[0]["Identificados"] == 2 and pd.isna(t.iloc[0]["Id. Evento"])


def test_proyeccion_con_ersp_concentrados_no_se_cae():
    meses = pd.period_range("2026-01", periods=12, freq="M")
    for serie in ([8] + [0] * 11, [0] * 11 + [9], [0] * 6 + [8] + [0] * 5):
        r = ciclo.proyectar(pd.Series(serie, index=meses, dtype=float), n_sim=200)
        assert r["suficiente"] is False and r["motivo"]
    r = ciclo.proyectar(pd.Series([2, 3, 1, 2, 4, 2, 3, 2, 1, 3, 2, 3], index=meses, dtype=float), n_sim=200)
    assert r["suficiente"] and all(p["ls"] < 200 for p in r["proyecciones"])


@pytest.mark.parametrize("texto, esperado", [
    ("Sin necesidad de ingreso a UCI.", {"uci": 0}),
    ("Se descartó ingreso a la UCI.", {"uci": 0}),
    ("No fue trasladado a UCI.", {"uci": 0}),
    ("Nunca ingresó a UCI.", {"uci": 0}),
    ("No requirió ventilación, pero ingresó a UCI.", {"uci": 1}),
    ("Procedimiento quirúrgico: ninguno", {}),
    ("Procedimiento quirúrgico: colecistectomía laparoscópica", {"servicio_quirurgico": 1}),
    ("Estancia de 3 días en UCI.", {"dias_uci": 3.0, "uci": 1}),
    ("Edad: 8 meses", {}),
    ("Edad: 45 años", {"edad": 45}),
])
def test_extraccion_respeta_negaciones_y_unidades(texto, esperado):
    from prototipo import extraccion
    assert {k: v for k, (v, _) in extraccion.extraer(texto).items()} == esperado


def test_excel_del_plan_no_guarda_formulas():
    import openpyxl
    from prototipo import vistas_ciclo
    p = pd.Series({"id_ev": 202, "proceso": "=1+1", "servicio": "+CMD", "nivel": "I", "comite": "-x", "responsable": "@y",
                   "fecha_plan": "2026-12-01", "objetivo": "=HYPERLINK(\"http://x\")", "indicador": "i", "basal": 1,
                   "meta": 0, "limite_ejecucion": "2027-02-01"})
    act = pd.DataFrame([{"id": 1, "id_plan": 1, "que": "=SUM(A1:A2)", "como": "c", "quien": "q", "inicio": "2026-12-02",
                         "fin": "2026-12-20", "donde": "d", "porque": "p", "costo": 0, "avance": 0}])
    hoja = openpyxl.load_workbook(io.BytesIO(vistas_ciclo._excel_plan(p, 1, act))).active
    assert not [c.coordinate for fila in hoja.iter_rows() for c in fila if c.data_type == "f"]


def test_base_de_datos_con_tiempo_limite_y_textos_largos(tmp_path):
    ruta = interoperabilidad.crear_base_demo(tmp_path / "h.sqlite", modelo_demo.tabla_demo())
    infinita = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT max(x) AS id_epicrisis, 't' AS texto FROM r"
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad, match="segundos"):
        interoperabilidad.leer_base(str(ruta), infinita, segundos=1)
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad, match="caracteres"):
        interoperabilidad.leer_base(str(ruta), "SELECT 'A' AS id_epicrisis, printf('%.*c', 200000, 'a') AS texto")
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad):
        interoperabilidad.leer_base(str(tmp_path), "SELECT * FROM historias")                 # una carpeta


def test_fhir_con_urn_uuid_y_formas_raras():
    t = modelo_demo.tabla_demo().head(2)
    b = interoperabilidad.bundle_desde_tabla(t)
    for e in b["entry"]:                                    # referencias internas del Bundle, como las de Synthea
        r = e["resource"]
        e["fullUrl"] = f"urn:uuid:{r.get('id', 'x')}"
        for campo in ("subject", "encounter"):
            if isinstance(r.get(campo), dict) and "/" in r[campo].get("reference", ""):
                r[campo]["reference"] = "urn:uuid:" + r[campo]["reference"].split("/")[-1]
        for c in (r.get("context") or {}).get("encounter") or []:
            c["reference"] = "urn:uuid:" + c["reference"].split("/")[-1]
    eps, inf = interoperabilidad.leer_fhir(json.dumps(b))
    assert inf["con_texto"] == 2 and len(eps) == 2
    raro = {"resourceType": "Bundle", "entry": [{"resource": "texto"}, {"resource": {"resourceType": "Encounter", "id": "E",
            "class": [{"coding": [{"code": "IMP"}]}], "period": "2026", "hospitalization": []}},
            {"resource": {"resourceType": "Composition", "encounter": {"reference": "Encounter/E"},
                          "section": [{"text": {"div": "<div>Texto de prueba suficientemente largo para el contrato.</div>"}}]}}]}
    eps, _ = interoperabilidad.leer_fhir(json.dumps(raro))
    assert len(eps) == 1
    with pytest.raises(interoperabilidad.ErrorInteroperabilidad):
        interoperabilidad.leer_fhir(json.dumps({"resourceType": "Bundle", "entry": [{"resource": {
            "resourceType": "Condition", "code": {"coding": "x"}, "encounter": {"reference": "Encounter/E"}}}]}))


def test_detecciones_antiguas_pasan_a_validar(tmp_path):
    db = tmp_path / "vieja.sqlite"
    con = sqlite3.connect(db)
    con.executescript(almacen.ESQUEMA.split("CREATE TABLE IF NOT EXISTS identificados")[0])
    con.execute("ALTER TABLE detecciones ADD COLUMN eventos_anexo02 TEXT NOT NULL DEFAULT '[]'") \
        if "eventos_anexo02" not in almacen.ESQUEMA.split("CREATE TABLE IF NOT EXISTS identificados")[0] else None
    for i, marca in (("A", 1), ("B", 0)):
        con.execute(f"INSERT INTO epicrisis VALUES ('{i}', 'x', '{{}}', '[]', 10, 'usuario', '2026-01-01')")
        con.execute(f"""INSERT INTO detecciones (id_epicrisis, probabilidad, marca, sin_codigo, cola, codigos_evento, corte,
                       modelo_sha256, modelo_tipo, version_contrato, fecha_hora)
                       VALUES ('{i}', 0.7, {marca}, 1, 'c', '[]', 0.5, 'h', 't', '1.0', 'f')""")
    con.commit()
    con.close()
    with almacen.conexion(db) as c:
        ide = almacen.identificados(c)
    assert ide.id_epicrisis.tolist() == ["A"] and ide.estado.tolist() == ["pendiente"]
    with almacen.conexion(db) as c:                     # la migración corre una sola vez
        assert len(almacen.identificados(c)) == 1
