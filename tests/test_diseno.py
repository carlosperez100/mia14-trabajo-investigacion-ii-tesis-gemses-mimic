# -*- coding: utf-8 -*-
"""Pruebas del aspecto de la interfaz (diseno.py, diseno.css y static/): cada imagen tiene autoría, la página funciona con las
fotos y sin ellas, no pide archivos a otros sitios, los textos se escapan y los conteos de la portada son los del tablero. Las
fotos no están en el repositorio, por su licencia. Solo datos inventados."""
import html
import re
import tomllib
from pathlib import Path

import pandas as pd
import pytest
from streamlit import config
from streamlit.testing.v1 import AppTest

from prototipo import almacen, anexo02_texto, contrato, detector, diseno, modelo_demo, rutas, vistas_ciclo
from prototipo.entrenar_local import entrenar

APP = Path(diseno.__file__).with_name("app.py")
IMAGENES = {p.stem for p in (diseno.ESTATICOS / "img").glob("*.webp")}


# ---------------------------------------------------------------- imágenes, tipografías y licencias
def test_cada_imagen_tiene_autoria():
    assert IMAGENES in (set(), set(diseno.CREDITOS))                    # o están todas las fotos o no hay ninguna
    usadas = {i for _, i in diseno._SERVICIOS} | {diseno.IMAGEN_SERVICIO_GENERICA, "portada"}
    codigo = APP.read_text(encoding="utf-8") + APP.with_name("vistas_ciclo.py").read_text(encoding="utf-8")
    usadas |= set(re.findall(r'"(etapa_[a-z]+)"', codigo))
    assert usadas == set(diseno.CREDITOS)                               # ninguna sin autoría y ninguna autoría de sobra
    numeros = [n for _, _, _, n in diseno.CREDITOS.values()]
    assert len(numeros) == len(set(numeros))                            # una foto no se repite con dos nombres
    tabla = diseno.creditos()
    assert all(autor in tabla and str(n) in tabla for _, autor, _, n in diseno.CREDITOS.values())


def test_la_carpeta_publica_solo_tiene_imagenes_tipografias_y_licencias():
    archivos = [p for p in diseno.ESTATICOS.rglob("*") if p.is_file()]
    assert {p.suffix for p in archivos} - {".webp"} == {".svg", ".woff2", ".txt", ".md"}
    assert max(p.stat().st_size for p in archivos) < 200_000


def test_las_fotos_no_entran_al_repositorio():
    reglas = (diseno.CARPETA.parent / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "prototipo/static/img/*.webp" in reglas and "no están en el repositorio" in diseno.creditos()


def _piezas_con_foto():
    return [diseno.portada_foto(), diseno.encabezado("a", "b", "c", "etapa_validar"),
            diseno.tarjetas_etapas([("etapa_validar", "a", "b", "Tablero", 1, "c")]), diseno.tarjetas_servicios([("UCI", 1, "ERSP", "")])]


@pytest.mark.parametrize("hay", [True, False])
def test_sin_las_fotos_cada_una_deja_un_panel(monkeypatch, hay):
    monkeypatch.setattr(diseno, "hay_foto", lambda nombre: hay)
    for pieza in _piezas_con_foto():
        assert pieza.count(".webp") == (1 if hay else 0) and pieza.count("panel-emblema") == (0 if hay else 1)
    textos = diseno.portada_foto() + diseno.nota_fotos() + diseno.pie()
    assert ("referencial" in textos) == hay and ("esta copia no las muestra" in diseno.creditos()) != hay
    assert ".panel-emblema" in diseno.estilos()


def test_si_falta_una_foto_se_sigue_diciendo_de_donde_son_las_demas(monkeypatch):
    monkeypatch.setattr(diseno, "hay_foto", lambda nombre: nombre != "portada")
    assert "referencial" in diseno.nota_fotos() and "referenciales" in diseno.pie()
    assert "esta copia no las muestra" not in diseno.creditos()


def test_la_pagina_no_pide_archivos_a_otros_sitios():
    css = diseno.estilos()
    assert "__" not in css and "@import" not in css and css.count("{") == css.count("}")
    direcciones = re.findall(r'url\("([^"]+)"\)', css)
    archivos = [diseno.ESTATICOS / u.removeprefix(diseno.ruta() + "/") for u in direcciones if not u.startswith("data:")]
    assert [p.suffix for p in archivos] == [".woff2"] * 4 and all(p.is_file() for p in archivos)
    assert [u.split(",")[0] for u in direcciones if u.startswith("data:")] == ["data:image/svg+xml;base64"]    # el emblema
    paginas = [css, diseno.portada_foto(), diseno.creditos(), diseno.pie(), diseno.marca(), diseno.enlace_vigia(),
               diseno.tarjetas_servicios([(s, 1, "ERSP", "") for s in diseno.SERVICIOS_DEMO])]
    assert not any(re.search(r"https?:|[\"'(]//", p) for p in paginas)


@pytest.mark.parametrize("base, esperado", [("", "/app/static/img/portada.webp"), ("tesis", "/tesis/app/static/img/portada.webp"),
                                            ("/tesis/", "/tesis/app/static/img/portada.webp")])
def test_ruta_de_las_imagenes_con_la_ruta_base_del_servidor(monkeypatch, base, esperado):
    monkeypatch.setattr(diseno, "hay_foto", lambda nombre: True)
    antes = config.get_option("server.baseUrlPath")
    try:
        config.set_option("server.baseUrlPath", base)
        assert diseno.ruta("img/portada.webp") == esperado and f'src="{esperado}"' in diseno.portada_foto()
    finally:
        config.set_option("server.baseUrlPath", antes)


# ---------------------------------------------------------------- servicios
def test_cada_servicio_de_la_demostracion_tiene_su_propia_imagen():
    imagenes = [diseno.imagen_servicio(s) for s in diseno.SERVICIOS_DEMO]
    assert len(set(imagenes)) == len(imagenes) == 8 and diseno.IMAGEN_SERVICIO_GENERICA not in imagenes
    historial, _ = modelo_demo.historial_demo(pd.Timestamp("2026-12-23").date())
    assert {s.upper() for s in historial.servicio} <= set(diseno.SERVICIOS_DEMO)


@pytest.mark.parametrize("servicio, imagen", [
    ("Unidad de cuidados intensivos médicos", "servicio_cuidados_intensivos"), ("UCI", "servicio_cuidados_intensivos"),
    ("cirugia cardiovascular", "servicio_cirugia_cardiovascular"), ("Cirugía de tórax", "servicio_cirugia_general"),
    ("Neurocirugía", "servicio_neurologia"), ("Medicina interna", "servicio_medicina"),
    ("UCI cardiovascular", "servicio_cuidados_intensivos"), ("Medicina, sede Santa Lucía", "servicio_medicina"),
    ("Pediatría", "servicio_hospitalizacion"), ("", "servicio_hospitalizacion")])
def test_imagen_segun_el_nombre_del_servicio(servicio, imagen):
    assert diseno.imagen_servicio(servicio) == imagen


def test_nombre_del_servicio_en_la_tarjeta():
    assert diseno.nombre_servicio("UNIDAD DE CUIDADOS INTENSIVOS") == "Unidad de Cuidados Intensivos"
    assert diseno.nombre_servicio("TRAUMATOLOGÍA") == "Traumatología" and diseno.nombre_servicio("uci") == "UCI"
    assert diseno.nombre_servicio("CIRUGÍA DE PIE") == "Cirugía de Pie"


def test_por_servicio_cuadra_con_los_ersp():
    ev, _ = modelo_demo.historial_demo(pd.Timestamp("2026-12-23").date())
    filas = vistas_ciclo.por_servicio(ev)
    assert sum(n for _, n, _ in filas) == len(ev) and [n for _, n, _ in filas] == sorted((n for _, n, _ in filas), reverse=True)
    for servicio, n, texto in filas:
        ids = ev[ev.servicio.str.upper() == servicio].id_ev.value_counts()
        assert n == ids.sum() and f"({ids.max()} de {n})" in texto
    empate = pd.DataFrame({"servicio": ["Medicina"] * 4, "id_ev": [202, 206, 202, 206]})
    assert vistas_ciclo.por_servicio(empate)[0][2].startswith("Eventos más frecuentes, con 2 cada uno: 202 · ")


# ---------------------------------------------------------------- textos
def test_el_aviso_dice_lo_que_no_se_debe_ingresar():
    for demo in (True, False):
        servidor = diseno.texto_aviso(True, demo)
        for parte in ("No ingrese historias clínicas ni datos de pacientes reales", "MIMIC-IV", "lo ven todos los usuarios",
                      "Borrar todo lo cargado"):
            assert parte in servidor
        assert ("sin valor clínico" in servidor) == demo
    assert "sin valor clínico" in diseno.texto_aviso(False, True) and diseno.texto_aviso(False, False) == ""


def test_los_textos_se_escapan():
    malo = '<img src=x onerror="alert(1)">'
    paginas = [diseno.tarjetas_servicios([(malo, 1, malo, malo)]), diseno.aviso(malo), diseno.encabezado(malo, malo, malo),
               diseno.seccion(malo, malo), diseno.estado([(malo, malo)]), diseno.ficha_modelo(malo, malo, malo),
               diseno.portada_texto(malo, malo, malo), diseno.botones([(malo, "Tablero")]),
               diseno.tarjetas_etapas([("etapa_validar", malo, malo, "Tablero", malo, malo)]), diseno.nivel(malo, 1, "#fff")]
    assert not any(re.search(r"<img src=x|<IMG SRC=X", p, re.I) for p in paginas)


# lo que Markdown y la biblioteca vuelven enlace, imagen, dibujo o ícono
CON_FORMATO = re.compile(r"(?<!\\)\[|!\[|https?://|www\.|\w@\w|:[a-z+-][\w/+-]*:|(?<!\\)&\w+;", re.I)


def test_lo_que_escribe_una_persona_se_muestra_tal_cual(pagina):
    """El servicio y el nombre de quien valida son texto libre: ni enlaces ni imágenes de otro sitio."""
    imagen, enlace = "![x](http://otro.example/x.png)", "[Ana](http://otro.example)"
    assert diseno.plano("Cirugía 2.º piso") == "Cirugía 2.º piso" and diseno.plano("**Ana**") == r"\*\*Ana\*\*"
    for suelto in (enlace, "Ana https://otro.example", "WWW.otro.example", "ana@otro.example", ":smile:", ":material/home:", "PA &lt;90"):
        visible = diseno.plano(suelto)
        assert CON_FORMATO.search(suelto) and not CON_FORMATO.search(visible) and re.sub(r"[\\\u2060]", "", visible) == suelto
    at = pagina.button(key="inicio_demo").click().run()
    with almacen.conexion() as con:
        ide = almacen.identificados(con, ["pendiente"])
        for f in ide.itertuples():
            almacen.confirmar(con, int(f.id), 202, "Hospitalización", imagen, "2026-12-01", enlace)
    at = at.radio(key="va_vista").set_value("Confirmados").run()
    aviso = next(e.value for e in at.info if "Validó" in e.value)
    assert not at.exception and diseno.plano(imagen) in aviso and diseno.plano(enlace) in aviso and not CON_FORMATO.search(aviso)


def test_lo_que_trae_un_archivo_se_muestra_tal_cual(pagina):
    """El identificador y las variables de un archivo también son texto libre. “www.otro.example” es un identificador válido."""
    ide, malo = "www.otro.example", "[Ana](http://otro.example)"
    assert contrato.id_valido(ide)
    texto = modelo_demo.tabla_demo().texto.iloc[0] + f"\n\n# Nota\n1. {malo} **x**, $5 y $6, <90"
    ep = contrato.Epicrisis(ide, texto, {"servicio": malo})
    det = detector.cargar(rutas.ruta_modelo_demo())
    with almacen.conexion() as con:
        almacen.guardar_lote(con, [ep], detector.detectar(det, [ep])[0], "lote")
        con.execute("DELETE FROM identificados")
        con.execute("INSERT INTO identificados (id_epicrisis, id_ev, fuente, creado) VALUES (?, 202, 'texto', '2026-12-24')", (ide,))
    vistos = detector.categorias_no_vistas(det, [ep])
    assert len(vistos) == 1 and malo in vistos[0]
    leido = {"dets": [], "errores": {ide: [malo]}, "omitidas": [ide], "avisos": vistos}
    informe = dict.fromkeys(("recursos", "hospitalizaciones", "con_texto", "con_resumen_alta_loinc", "con_codigos_cie"), 1)
    casos = [("Una historia clínica", "res_una", {"errores": [malo]}, 1),
             ("Lote (CSV)", "res_lote", leido | {"csv": b""}, 2),
             ("HL7 FHIR R4", "res_fhir", leido | {"informe": informe | {"sin_texto": [ide]}}, 4),
             ("Base de datos de historias clínicas", "res_bd", leido, 3),
             ("Base de datos de historias clínicas", "res_bd", {"error": malo}, 1)]
    at = pagina.toggle(key="va_detalle").set_value(True).run()                       # con el registro detallado a la vista
    for modo, clave, resultado, n in casos:
        at.session_state[clave] = resultado
        at = at.radio(key="modo_entrada").set_value(modo).run()
        textos = [e.value for tipo in ("error", "warning", "caption", "info", "markdown") for e in at.get(tipo) if "otro" in e.value]
        assert not at.exception and len(textos) == n + 2, modo                      # y el título de la historia, en “2 · Validar” y en su detalle
        assert not any(CON_FORMATO.search(t) for t in textos), modo
    hojas = [e.proto.body for e in at.get("html") if 'class="epicrisis' in e.proto.body]
    assert len(hojas) == 2 and all(html.escape(texto) in h for h in hojas)          # el texto clínico, letra por letra


def test_cada_pieza_abre_su_pestana():
    botones = diseno.botones([(p, p) for p in diseno.PESTANAS])
    assert re.findall(r'data-ir="(\d+)">([^<]+)<', botones) == [(str(i), p) for i, p in enumerate(diseno.PESTANAS)]
    with pytest.raises(ValueError):
        diseno.botones([("Otra", "Una pestaña que no existe")])


# ---------------------------------------------------------------- la página completa
@pytest.fixture(scope="module")
def modelo_entrenado(tmp_path_factory):
    d = modelo_demo.generar_epicrisis(n=240, semilla=11)
    ruta = tmp_path_factory.mktemp("modelo") / "modelo_demo.joblib"
    ficha = entrenar(d.drop(columns=["y", "id_ev"]), d.y.values, ruta, "demostracion", {"datos": "prueba"}, idioma="español")
    anexo02_texto.entrenar(d.text, d.id_ev, anexo02_texto.ruta_companero(ruta), ficha["sha256"], idioma="español")
    return ruta


@pytest.fixture
def pagina(modelo_entrenado, monkeypatch):
    """La aplicación en modo servidor, con el modelo de demostración y sin datos cargados."""
    for origen in modelo_entrenado.parent.iterdir():
        (rutas.dir_datos() / origen.name).write_bytes(origen.read_bytes())
    monkeypatch.setenv("PROTOTIPO_SERVIDOR", "1")
    monkeypatch.setenv("PROTOTIPO_CONTENEDOR", "1")
    return AppTest.from_file(str(APP), default_timeout=90).run()


def _html(at, clase):
    return next(e.proto.body for e in at.get("html") if f'class="{clase}' in e.proto.body)


def test_la_portada_sin_datos_ofrece_la_demostracion_y_sus_conteos_son_los_del_tablero(pagina):
    assert not pagina.exception and [t.label for t in pagina.tabs] == diseno.PESTANAS
    assert 'class="dato"' not in _html(pagina, "rejilla etapas")        # sin datos no se muestra ningún número
    assert _html(pagina, "rejilla servicios").count("<article") == 8

    at = pagina.button(key="inicio_demo").click().run()
    assert not at.exception
    cifras = {m.label: m.value for m in at.metric}
    portada = [int(n) for n in re.findall(r'class="dato"><b>(\d+)</b>', _html(at, "rejilla etapas"))]
    tablero = [int(cifras[k]) for k in ("Eventos identificados", "Pendientes de validar", "ERSP confirmados (12 meses)",
                                        "Planes de acción en ejecución", "Eventos que persisten")]
    assert portada == tablero and min(portada) > 0
    servicios = [int(n) for n in re.findall(r'class="dato"><b>(\d+)</b>', _html(at, "rejilla servicios"))]
    assert sum(servicios) == int(cifras["ERSP confirmados (12 meses)"])
    with almacen.conexion() as con:
        assert len(almacen.detecciones(con)) == int(cifras["Historias clínicas analizadas"]) == 10 + modelo_demo.N_AZAR


def test_el_aviso_se_ve_en_la_pagina(pagina):
    assert "No ingrese historias clínicas" in _html(pagina, "aviso")
    regla = re.search(r"\.aviso\s*\{([^}]*)\}", diseno.estilos()).group(1)
    assert not re.search(r"display:\s*none|visibility:\s*hidden|opacity:\s*0", regla)


def test_cada_pestana_muestra_su_contenido(pagina):
    titulos = {"Inicio": "Eventos adversos en la historia clínica electrónica", "Tablero": "Tablero de eventos adversos",
               "1 · Identificar": "Identificar eventos adversos", "2 · Validar": "Validar: confirmar", "3 · Priorizar": "Priorizar con la Matriz",
               "4 · Gestionar": "Gestionar: plan de acción", "5 · Verificar y proyectar": "Verificar y proyectar",
               "Aprendizaje": "Aprendizaje: el modelo aprende", "Acerca del sistema": "Acerca del prototipo"}
    assert [t.label for t in pagina.tabs] == list(titulos)
    for t in pagina.tabs:
        assert re.search(rf"<h[12][^>]*>{re.escape(titulos[t.label])}", "".join(e.proto.body for e in t.get("html"))), t.label


def test_la_carpeta_publica_esta_activa_y_la_pagina_lleva_el_guion():
    c = tomllib.loads((diseno.CARPETA / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert c["server"]["enableStaticServing"] is True
    assert c["client"]["toolbarMode"] == "minimal"               # sin el menú general, que está en inglés
    assert "diseno.GUION_PESTANAS" in APP.read_text(encoding="utf-8") and "ir-a-pestana" in diseno.GUION_PESTANAS


def test_sin_modelo_no_se_ofrece_la_demostracion(monkeypatch):
    monkeypatch.setenv("PROTOTIPO_SERVIDOR", "1")
    monkeypatch.setenv("PROTOTIPO_CONTENEDOR", "1")
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not at.exception and "inicio_demo" not in [b.key for b in at.button]


def test_boton_lateral_carga_y_al_confirmar_la_portada_lo_descuenta_y_sigue_avisando(pagina):
    at = next(b for b in pagina.sidebar.button if b.label == "Cargar la demostración completa").click().run()
    with almacen.conexion() as con:
        ide = almacen.identificados(con, ["pendiente"])
        assert len(almacen.detecciones(con)) == 10 + modelo_demo.N_AZAR
        f = ide[ide.id_ev.notna()].iloc[0]
        almacen.confirmar(con, int(f.id), int(f.id_ev), "Hospitalización", "MEDICINA", "2026-12-01", "Prueba")
    at = at.run()
    n = [int(x) for x in re.findall(r'class="dato"><b>(\d+)</b>', _html(at, "rejilla etapas"))]
    assert n[1] == len(ide) - 1 and n[0] == len(ide)
    assert "datos inventados" in " ".join(e.proto.body for e in at.get("html") if 'class="seccion"' in e.proto.body).lower()
