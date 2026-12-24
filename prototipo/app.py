# -*- coding: utf-8 -*-
"""
INTERFAZ del prototipo (Streamlit): el ciclo completo de los eventos adversos de la historia clínica, según la Directiva
N.° 7-OGCyH-ESSALUD-2020 V.01: tablero, 1) identificar (texto, CSV, HL7 FHIR R4 o base de datos), 2) validar (confirmar o
no confirmar con motivo), 3) priorizar con la Matriz de Priorización GEMSES, 4) gestionar con el plan de acción y
5) verificar si el evento reaparece y proyectar la tendencia a 3, 6 y 12 meses. En “Aprendizaje”, el modelo de demostración
aprende por tandas de lo que se valida (vista_aprendizaje.py y aprendizaje.py). El aspecto (estilos, imágenes y piezas de la
portada) está en diseno.py y diseno.css.

Ejecutar desde la raíz del repositorio:   streamlit run prototipo/app.py
Atiende solo en 127.0.0.1 (prototipo/.streamlit/config.toml, que Streamlit lee desde la carpeta del script) y se
detiene si la dirección de escucha es otra, salvo en el contenedor. No muestra términos, coeficientes ni resaltados del
modelo. En el servidor de demostración (PROTOTIPO_SERVIDOR=1, prototipo/compose.vps.yml) usa solo el modelo de
demostración y avisa que no se ingresen epicrisis reales.
"""
import io
import json
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from prototipo import (almacen, aprendizaje, catalogo, contrato, detector, diseno, extraccion, gemses,  # noqa: E402
                       interoperabilidad, modelo_demo, revision, vista_aprendizaje, vistas_ciclo)
from prototipo.rutas import dir_datos, modo_servidor  # noqa: E402

st.set_page_config(page_title="Eventos adversos en la historia clínica · ciclo de gestión", page_icon=str(diseno.EMBLEMA),
                   layout="wide")

# Privacidad: fuera del contenedor, la aplicación solo atiende en esta máquina. En el contenedor escucha en 0.0.0.0: en
# local el puerto se publica solo en 127.0.0.1 (compose.yaml) y en el servidor no se publica (compose.vps.yml, Traefik
# con contraseña).
if os.environ.get("PROTOTIPO_CONTENEDOR") != "1" and st.get_option("server.address") not in ("127.0.0.1", "localhost", "::1"):
    st.error("Por privacidad, el prototipo solo atiende en esta máquina (127.0.0.1), como fija prototipo/.streamlit/config.toml. "
             "Se detuvo porque la dirección de escucha es otra.")
    st.stop()

# La traducción automática del navegador altera el DOM de Streamlit y rompe la página; además, el manual v2 prohíbe
# usar la traducción para decidir o citar. Se marca la página como no traducible.
components.html("""<script>
try { const d = window.parent.document; d.documentElement.setAttribute('translate', 'no');
      d.documentElement.classList.add('notranslate');
      if (!d.querySelector('meta[name="google"]')) { const m = d.createElement('meta'); m.name = 'google';
        m.content = 'notranslate'; d.head.appendChild(m); } } catch (e) {}
""" + diseno.GUION_PESTANAS + "</script>", height=0)

st.html(diseno.estilos())
st.logo(str(diseno.EMBLEMA), size="large")

COLOR_NIVEL = vistas_ciclo.TINTE_NIVEL      # Verde, Amarillo y Rojo del num. 19.12, en tintes claros
# La cola guardada no cambia (contrato.COLAS); en pantalla se dice de qué código se trata: el CIE del alta, no el Id. de
# Evento del Anexo N.° 02.
COLA_TEXTO = {contrato.COLAS["sin_codigo"]: "Marcada, sin código CIE de evento en el alta (posible evento no codificado)",
              contrato.COLAS["con_codigo"]: "Marcada, con código CIE de evento en el alta",
              contrato.COLAS["no_marcada"]: "No marcada"}
CLAVES_EVENTO = {"ev_cita": "", "ev_grav": "E", "ev_d2b": "b", "ev_nexo": "C4", "ev_vb0": False, "ev_vb1": False,
                 "ev_vb2": False, "ev_d3": "No", "ev_ersp": "EA", "ev_crit": "", "ev_cdes": "", "ev_e0": False,
                 "ev_e1": False, "ev_e2": False, "ev_e3": False, "ev_proc": "Hospitalización", "ev_serv": "",
                 "ev_dudoso": False, "ev_motivo": "", "ev_nota": ""}

st.session_state.setdefault("revisor", "Revisor 1")
for k, v in CLAVES_EVENTO.items():
    st.session_state.setdefault(k, v)


# ---------------------------------------------------------------- recursos
@st.cache_resource(show_spinner=False, max_entries=3)      # sin aviso de carga: movería las pestañas y la página volvería a Inicio
def _detector(ruta, marca_tiempo, sha256, sha256_anexo02):   # la fecha de modificación entra a la clave: un modelo reentrenado se recarga
    return detector.cargar(ruta, sha256, sha256_anexo02)


def obtener_detector():
    """Modelo en uso: el activo o la versión que aprendió de las validaciones y que aprobó una persona (aprendizaje.py)."""
    ruta, *huellas = aprendizaje.modelo_en_uso()[1]
    if not ruta.exists():
        return None, f"No se encontró el modelo ({ruta.name})."
    try:
        return _detector(str(ruta), ruta.stat().st_mtime, *huellas), None
    except detector.ErrorModelo as e:
        return None, str(e)


@st.cache_data
def ejemplos():
    return modelo_demo.tabla_demo()


def avisar(clave, tipo, texto):
    st.session_state[clave] = (tipo, texto)


def mostrar_aviso(clave):
    if clave in st.session_state:
        tipo, texto = st.session_state.pop(clave)
        getattr(st, tipo)(texto)


# ---------------------------------------------------------------- acciones (callbacks)
def _entrenar_demo():
    modelo_demo.main()
    _detector.clear()
    avisar("aviso_lateral", "success", "Modelo de demostración entrenado.")


def _cargar_epicrisis_demo():
    det, _ = obtener_detector()
    eps = {e.id_epicrisis: e for e in (contrato.desde_fila(r) for r in ejemplos().to_dict("records"))}
    dets, errores = detector.detectar(det, list(eps.values()))
    with almacen.conexion() as con:
        omitidas = almacen.guardar_lote(con, list(eps.values()), dets, "demo", reemplazar=True,
                                        accion="demo_epicrisis_cargadas", solo_origen="demo")
    if errores:
        avisar("aviso_lateral", "error", "No cumplen el contrato: " + ", ".join(errores))
    else:
        avisar("aviso_lateral", "success", f"{len(dets) - len(omitidas)} historias clínicas inventadas procesadas por el "
                                           "modelo; sus revisiones anteriores se reiniciaron." + _aviso_omitidas(omitidas))


def _aviso_omitidas(omitidas):
    if not omitidas:
        return ""
    return (f" No se tocaron {len(omitidas)} identificadores que ya existían con datos cargados por un usuario: "
            + diseno.plano(", ".join(omitidas[:5])) + ("…" if len(omitidas) > 5 else "") + ".")


def _cargar_epicrisis_al_azar():
    det, _ = obtener_detector()
    semilla, eps = modelo_demo.epicrisis_al_azar()
    dets, errores = detector.detectar(det, eps)
    with almacen.conexion() as con:
        habia_tanda = con.execute("SELECT COUNT(*) FROM epicrisis WHERE id_epicrisis LIKE 'AZAR-%' AND origen = 'demo'"
                                  ).fetchone()[0] > 0
        omitidas = almacen.guardar_lote(con, eps, dets, "demo", reemplazar=True, accion="demo_azar_cargadas",
                                        solo_origen="demo")
        almacen.registrar(con, "demo_azar_semilla", None, f"semilla={semilla}; n={len(eps)}; omitidas={len(omitidas)}")
    if errores:
        avisar("aviso_lateral", "error", "No cumplen el contrato: " + ", ".join(errores))
    else:
        guardadas = [d for d in dets if d.id_epicrisis not in set(omitidas)]
        marcadas = sum(1 for d in guardadas if d.marca)
        avisar("aviso_lateral", "success", f"{len(guardadas)} historias clínicas inventadas al azar (semilla {semilla}); el "
                                           f"modelo marcó {marcadas}."
                                           + (" La tanda anterior, con sus eventos y cierres, se reemplazó." if habia_tanda else "")
                                           + _aviso_omitidas(omitidas))


def _cargar_historial_demo():
    eventos, planes = modelo_demo.historial_demo(date.today())
    with almacen.conexion() as con:
        almacen.cargar_historial_demo(con, eventos, planes)
    avisar("aviso_lateral", "success", f"Historial inventado de 24 meses: {len(eventos)} ERSP confirmados y {len(planes)} planes "
                                       "de acción; el historial cargado antes se reemplazó.")


def _cargar_todo_demo():
    _cargar_epicrisis_demo()
    _cargar_epicrisis_al_azar()
    _cargar_historial_demo()
    with almacen.conexion() as con:
        n = len(almacen.identificados(con, ["pendiente"]))
    avisar("aviso_lateral", "success", f"Demostración completa cargada: {len(ejemplos())} historias de ejemplo, "
                                       f"{modelo_demo.N_AZAR} al azar y el historial de 24 meses. {n} eventos esperan validación.")


def _borrar_demo():
    with almacen.conexion() as con:
        n_e, n_v = almacen.borrar_demo(con)
        versiones = len(aprendizaje.versiones(con))
    avisar("aviso_lateral", "info", f"Datos de demostración borrados: {n_e} historias clínicas y {n_v} ERSP."
           + (" Las versiones aprendidas conservan sus ejemplos: se borran en “Aprendizaje”." if versiones else ""))


def _borrar_todo():
    st.session_state.pop("ap_vista", None)
    try:
        versiones, n_e, n_v = aprendizaje.reiniciar(todo=True)   # las versiones aprendidas también guardan historias
    except (almacen.BaseOcupada, aprendizaje.ErrorAprendizaje) as e:
        avisar("aviso_lateral", "error", str(e))
        return
    aprendidas = f"; también {versiones} {'versión aprendida' if versiones == 1 else 'versiones aprendidas'}" if versiones else ""
    avisar("aviso_lateral", "info", f"Se borró todo lo cargado: {n_e} historias clínicas y {n_v} eventos{aprendidas}.")


def _prefill_ejemplo():
    sel = st.session_state.get("ejemplo_sel")
    if not sel:
        return
    fila = ejemplos().set_index("id_epicrisis").loc[sel]
    st.session_state.update(f_id=sel, f_texto=fila.texto, f_codigos=fila.codigos_cie, f_version=int(fila.version_cie or 10),
                            f_reemplazar=False)         # reemplazar borra la revisión: solo si el revisor lo marca


def _ejemplo_sin_cambios(ep):
    """El ejemplo inventado, con los datos de su archivo, si la historia es uno de ellos sin cambios en el texto ni en los códigos.
    Del texto se comparan las palabras, porque el navegador puede cambiar los saltos de línea."""
    def datos(x):
        return x.id_epicrisis, x.texto.split(), x.codigos_cie, x.version_cie
    return next((e for e in map(contrato.desde_fila, ejemplos().to_dict("records")) if datos(e) == datos(ep)), None)


def _detectar_una():
    det, _ = obtener_detector()
    s = st.session_state
    ep = contrato.Epicrisis(s.get("f_id", "").strip(), s.get("f_texto", ""), {},
                            contrato.leer_codigos(s.get("f_codigos", "")), int(s.get("f_version", 10)))
    ejemplo = _ejemplo_sin_cambios(ep)
    if ejemplo:
        ep.texto = ejemplo.texto
    ep, tomadas = extraccion.completar(ep, det.categorias())        # nadie llena variables a mano: salen del texto
    dets, errores = detector.detectar(det, [ep])
    if errores:
        s["res_una"] = {"errores": sum(errores.values(), [])}
        return
    res = {"deteccion": dets[0].como_dict(), "avisos": detector.categorias_no_vistas(det, [ep]),
           "variables": extraccion.resumen({}, tomadas)}
    if ejemplo:
        res["en_la_demostracion"] = detector.detectar(det, [ejemplo])[0][0].probabilidad
    with almacen.conexion() as con:
        if almacen.existe(con, ep.id_epicrisis) and not s.get("f_reemplazar"):
            res["info"] = (f"La historia clínica {diseno.plano(ep.id_epicrisis)} ya estaba registrada: la detección se muestra, pero "
                           "no se guardó. Para guardarla de nuevo y reiniciar su revisión, se marca “Reemplazar”.")
            s["res_una"] = res
            return
        almacen.guardar_epicrisis(con, ep, "demo" if ejemplo else "usuario", reemplazar=True)
        almacen.guardar_deteccion(con, dets[0])
    s["res_una"] = res


def _reset_evento():
    for k, v in CLAVES_EVENTO.items():
        st.session_state[k] = v
    st.session_state.pop("ev_idev", None)
    st.session_state["ev_fecha"] = date.today()


def _registrar_evento(id_epicrisis, texto, origen):
    s = st.session_state
    ev = {"id_epicrisis": id_epicrisis, "cita_ancla": s.ev_cita, "gravedad": s.ev_grav, "d2b": s.ev_d2b, "nexo": s.ev_nexo,
          "via_b": [s.ev_vb0, s.ev_vb1, s.ev_vb2], "intencional": s.ev_d3 == "Sí", "ersp": s.ev_ersp,
          "criterio_ec": s.ev_crit or None, "cita_desenlace": s.ev_cdes, "elementos_54": [s.ev_e0, s.ev_e1, s.ev_e2, s.ev_e3],
          "id_ev": s.get("ev_idev"), "proceso": s.ev_proc, "servicio": s.ev_serv.strip(), "dudoso": s.ev_dudoso,
          "motivo_dudoso": s.ev_motivo or None}
    errores = revision.validar(ev, texto)
    if errores:
        s["ev_resultado"] = ("error", errores)
        return
    ev.update(fecha=s.ev_fecha.isoformat(), via="A" if ev["nexo"] == "C4" else "B",
              confianza=revision.confianza(ev["nexo"], ev["dudoso"]), nota=s.ev_nota.strip() or None,
              revisor=s.revisor.strip() or "Revisor", origen=origen, estado=revision.estado_inicial(ev))
    if ev["ersp"] != "EC":
        ev.update(criterio_ec=None, cita_desenlace=None)
    with almacen.conexion() as con:
        id_evento = almacen.guardar_evento(con, ev)
    if ev["ersp"] == "EC":
        nota = " (evento centinela: pasa a adjudicación)."
    else:
        nota = " (dudoso: pasa a adjudicación)." if ev["dudoso"] else "."
    s["ev_resultado"] = ("ok", f"Evento {id_evento} registrado: {catalogo.etiqueta(ev['id_ev'])}{nota}")
    _reset_evento()


def _estado_evento(id_evento, estado):
    with almacen.conexion() as con:
        almacen.cambiar_estado(con, id_evento, estado, st.session_state.revisor)


def _cerrar(id_epicrisis, resultado):
    motivo = st.session_state.get("rev_motivo") or None if resultado == "sin_eventos" else None
    with almacen.conexion() as con:
        almacen.cerrar(con, id_epicrisis, resultado, st.session_state.revisor, motivo)
    st.session_state["rev_confirma"] = False
    st.session_state["rev_motivo"] = ""


def _reabrir(id_epicrisis):
    with almacen.conexion() as con:
        almacen.reabrir(con, id_epicrisis, st.session_state.revisor)


def _guardar_impactos(tabla):
    with almacen.conexion() as con:
        for id_ev, f in tabla.iterrows():
            if f[["C", "D", "E", "F"]].notna().all():
                almacen.guardar_impacto(con, id_ev, f.C, f.D, f.E, f.F)


# ---------------------------------------------------------------- barra lateral
def barra_lateral(det, error):
    with st.sidebar:
        st.html(diseno.marca())
        version = aprendizaje.modelo_en_uso()[0]
        if det is None and version:
            st.error(f"La versión {version['version']} del modelo no se puede abrir. {error} En “Aprendizaje” se vuelve a otra.")
        elif det is None:
            st.error(error)
            st.button("Entrenar el modelo de demostración", on_click=_entrenar_demo, type="primary", width="stretch")
        else:
            if version:
                ficha = (f"Modelo de demostración · versión\u00a0{version['version']}",
                         f"Aprendió de las 600 historias iniciales y de {version['n_decisiones']} validadas, "
                         + (f"de las cuales {version['n_usuarios']} cargó un usuario y se declararon inventadas" if version["n_usuarios"]
                            else "todas inventadas") + ". Sin valor clínico.")
            elif det.es_demo:
                ficha = "Modelo de demostración", "Entrenado con historias clínicas inventadas, sin valor clínico."
            else:
                ficha = "Modelo local", "Configuración actual (D2, A+B+C, corte 0.5)."
            st.html(diseno.ficha_modelo(*ficha, det.sha256[:16]))
            for a in det.avisos:
                st.warning(a)
        st.text_input("Revisor", key="revisor", help="Nombre o código de quien revisa; queda en la bitácora.")
        st.button("Cargar la demostración completa", on_click=_cargar_todo_demo, type="primary", width="stretch",
                  disabled=det is None or not det.es_demo,
                  help="Las 10 historias de ejemplo, 100 al azar y un historial inventado de 24 meses con planes de acción.")
        with st.expander("Más opciones de demostración"):
            st.button("Cargar o reiniciar las 10 historias clínicas inventadas", on_click=_cargar_epicrisis_demo, disabled=det is None,
                      width="stretch")
            st.button(f"Cargar {modelo_demo.N_AZAR} historias clínicas inventadas al azar", on_click=_cargar_epicrisis_al_azar,
                      disabled=det is None or not det.es_demo, width="stretch",
                      help="Solo con el modelo de demostración. Cada clic genera una tanda nueva con la plantilla de ese "
                           "modelo y reemplaza la anterior, con los eventos y cierres que se hayan registrado en ella. No "
                           "llevan códigos CIE. Como salen de la misma plantilla del entrenamiento, no sirven para medir el "
                           "desempeño del modelo.")
            st.button("Cargar o reiniciar el historial inventado de 24 meses (ERSP y planes)", on_click=_cargar_historial_demo,
                      width="stretch")
            st.button("Borrar los datos de demostración", on_click=_borrar_demo, width="stretch")
        if modo_servidor():
            st.button("Borrar todo lo cargado (también lo que pegaron o subieron otros usuarios)", on_click=_borrar_todo,
                      width="stretch")
        mostrar_aviso("aviso_lateral")
        if modo_servidor() and st.get_option("server.baseUrlPath"):     # módulo de GEM·VigIA en el mismo dominio
            st.html(diseno.enlace_vigia())


# ---------------------------------------------------------------- 1. detección
def tab_deteccion(det):
    st.html(diseno.encabezado(
        "Etapa 1 de 5", "Identificar eventos adversos en la historia clínica",
        "El modelo calcula la probabilidad de evento adverso de la historia clínica y la marca con el corte de 0.5. "
        + ("En las marcadas, propone el Id. de Evento del Anexo N.° 02 que describe el texto. Un código CIE-10 con un solo "
           "evento equivalente también propone el suyo. " if det is not None and det.anexo02 else "")
        + "Cada evento identificado pasa a la pestaña “2 · Validar”, donde una persona lo confirma o no.", "etapa_identificar"))
    if det is None:
        st.info("Primero se necesita un modelo (ver la barra lateral).")
        return
    modo = st.radio("Entrada", ["Una historia clínica", "Lote (CSV)", "HL7 FHIR R4", "Base de datos de historias clínicas"],
                    horizontal=True, key="modo_entrada")
    if modo == "Una historia clínica":
        formulario_una(det)
    elif modo == "Lote (CSV)":
        formulario_lote(det)
    elif modo == "HL7 FHIR R4":
        formulario_fhir(det)
    else:
        formulario_base(det)
    st.markdown("##### Historias clínicas procesadas")
    tabla_detecciones()


def formulario_una(det):
    st.selectbox("Cargar una historia clínica inventada de ejemplo", [""] + ejemplos().id_epicrisis.tolist(), key="ejemplo_sel",
                 on_change=_prefill_ejemplo)
    with st.form("f_detectar"):
        c1, c2 = st.columns([1, 2])
        c1.text_input("Identificador", key="f_id", help="Letras, dígitos, guion, guion bajo o punto. No se usan identificadores de MIMIC-IV.")
        c1.text_input("Códigos CIE del alta, separados por “;”", key="f_codigos")
        c1.radio("Versión CIE", [10, 9], horizontal=True, key="f_version")
        c1.checkbox("Reemplazar si el identificador ya existe", key="f_reemplazar")
        c2.text_area(f"Epicrisis de la historia clínica (texto en {det.idioma})", height=300, key="f_texto", max_chars=20000 if modo_servidor() else None)
        c1.caption("Las variables de la hospitalización (edad, sexo, servicio, destino al alta, estancia, UCI…) se toman "
                   "del texto. Lo que la historia no consigna no se considera.")
        st.form_submit_button("Detectar", type="primary", on_click=_detectar_una)
    res = st.session_state.pop("res_una", None)
    if res and res.get("errores"):
        st.error("La historia clínica no cumple el contrato de entrada:\n\n" + "\n".join(f"- {diseno.plano(e)}" for e in res["errores"]))
    elif res:
        if res.get("info"):
            st.info(res["info"])
        d = res["deteccion"]
        c1, c2, c3 = st.container(key="cifras_una").columns(3)
        c1.metric("Probabilidad", f"{d['probabilidad']:.3f}")
        c2.metric("Marca (corte 0.5)", "Sí" if d["marca"] else "No")
        c3.metric("Código CIE de evento en el alta", "—" if not d["marca"] else "No tiene" if d["sin_codigo"] else "Sí tiene",
                  help="Se refiere a los códigos CIE del alta, no al Id. de Evento del Anexo N.° 02.")
        otra = f"{res.get('en_la_demostracion', d['probabilidad']):.3f}"
        if otra != f"{d['probabilidad']:.3f}":
            st.caption(f"Al cargar la demostración, este ejemplo da {otra}, porque ahí las variables vienen en su archivo. Aquí salen "
                       "del texto.")
        if d["marca"] and d["sin_codigo"]:
            st.caption("El modelo marcó la historia y el alta no trae ningún código CIE de evento adverso: es un posible "
                       "evento no codificado. El Id. de Evento del Anexo N.° 02 es otra cosa: lo propone el texto.")
        if d.get("eventos_anexo02"):
            st.success("Evento identificado (Anexo N.° 02): " + "; ".join(
                f"{catalogo.etiqueta(e['id_ev'])}, probabilidad {e['probabilidad']:.2f}" for e in d["eventos_anexo02"])
                + ". Pasa a “2 · Validar”.")
        elif d["marca"] and det.anexo02:
            st.info("El modelo marcó la historia, pero no propone un Id. de Evento con probabilidad de 0.5 o más. Pasa a "
                    "“2 · Validar” como evento por tipificar.")
        codigos_evento = [c for c in d["codigos_evento"] if c["es_evento"]]
        if codigos_evento:
            st.write("Códigos de evento encontrados: " + "; ".join(f"{diseno.plano(c['codigo'])} ({c['motivo']})" for c in codigos_evento))
        else:
            st.write("El alta no trae ningún código CIE de evento adverso.")
        for a in res.get("avisos", []):
            st.warning(diseno.plano(a))
        if res.get("variables"):
            v = pd.DataFrame(res["variables"])
            n = int((v.Valor != "No consta").sum())
            with st.expander(f"Variables tomadas de la historia clínica: {n} de {len(v)} (lo que no consta no se considera)",
                             expanded=True):
                st.dataframe(v.sort_values("Valor", key=lambda s: s.eq("No consta"), kind="stable"), hide_index=True,
                             width="stretch")


def _procesar_lote():
    s = st.session_state
    det, _ = obtener_detector()
    df = pd.read_csv(s.f_lote, dtype=str, keep_default_na=False)
    falta = {"id_epicrisis", "texto"} - set(df.columns)
    if falta:
        s["res_lote"] = {"error": f"Faltan las columnas {sorted(falta)}."}
        return
    cats = det.categorias()
    eps = [extraccion.completar(contrato.desde_fila(r), cats)[0] for r in df.to_dict("records")]   # el texto completa lo que falta
    if len({e.id_epicrisis for e in eps}) < len(eps):
        s["res_lote"] = {"error": "El CSV repite identificadores de historia clínica."}
        return
    dets, errores = detector.detectar(det, eps)
    with almacen.conexion() as con:
        omitidas = almacen.guardar_lote(con, eps, dets, "lote", reemplazar=s.f_lote_reemplazar)
    s["res_lote"] = {"dets": dets, "errores": errores, "omitidas": omitidas,
                     "csv": contrato.tabla_salida(dets).to_csv(index=False).encode("utf-8-sig")}


def formulario_lote(det):
    st.caption("Columnas: id_epicrisis, texto, las 18 variables (opcionales), codigos_cie (separados por “;”) y version_cie. "
               "La salida no repite el texto. Ejemplo: prototipo/datos_demo/epicrisis_demo.csv.")
    st.file_uploader(f"CSV de entrada (hasta {st.get_option('server.maxUploadSize')} MB)", type=["csv"], key="f_lote", on_change=lambda: st.session_state.pop("res_lote", None))
    st.checkbox("Reemplazar las historias clínicas que ya existan", key="f_lote_reemplazar")
    st.button("Procesar el lote", type="primary", on_click=_procesar_lote, disabled=st.session_state.get("f_lote") is None)
    res = st.session_state.get("res_lote")
    if not res:
        return
    if res.get("error"):
        st.error(res["error"])
        return
    dets = res["dets"]
    st.success(f"{len(dets)} historias clínicas procesadas; {sum(d.marca for d in dets)} marcadas; "
               f"{sum(d.marca and d.sin_codigo for d in dets)} marcadas no tienen código CIE de evento en el alta.")
    if res["errores"]:
        st.error("No cumplen el contrato: " + diseno.plano("; ".join(f"{k}: {' '.join(v)}" for k, v in res["errores"].items())))
    if res["omitidas"]:
        st.warning(f"Ya existían y no se reemplazaron: {diseno.plano(', '.join(res['omitidas']))}.")
    st.download_button("Descargar el resultado del lote (CSV, sin texto)", res["csv"], "resultado_lote.csv", "text/csv",
                       on_click="ignore")


def _guardar_importadas(det, eps, origen, reemplazar):
    if len({e.id_epicrisis for e in eps}) < len(eps):
        return {"error": "La fuente repite identificadores de historia clínica."}
    cats = det.categorias()
    eps = [extraccion.completar(e, cats)[0] for e in eps]          # la fuente manda; el texto completa lo que falta
    dets, errores = detector.detectar(det, eps)
    with almacen.conexion() as con:
        omitidas = almacen.guardar_lote(con, eps, dets, origen, reemplazar=reemplazar, accion=f"{origen}_procesado")
    return {"dets": dets, "errores": errores, "omitidas": omitidas, "avisos": detector.categorias_no_vistas(det, eps)}


def _mostrar_importadas(res):
    if res.get("error"):
        st.error(diseno.plano(res["error"]))
        return
    dets = res["dets"]
    n_ev = sum(len(d.eventos_anexo02) for d in dets)
    st.success(f"{len(dets)} historias clínicas procesadas; {sum(d.marca for d in dets)} marcadas; {n_ev} eventos "
               "identificados con su Id. del Anexo N.° 02. Pasan a “2 · Validar”.")
    if res["errores"]:
        st.error("No cumplen el contrato: " + diseno.plano("; ".join(f"{k}: {' '.join(v)}" for k, v in res["errores"].items())))
    if res["omitidas"]:
        st.warning(f"Ya existían y no se reemplazaron: {diseno.plano(', '.join(res['omitidas'][:20]))}.")
    for a in res.get("avisos", [])[:10]:
        st.caption(diseno.plano(a))


def formulario_fhir(det):
    st.caption("Bundle de HL7 FHIR R4 en JSON. Cada Encounter es una hospitalización; el texto de la epicrisis sale del "
               "DocumentReference o la Composition enlazada (preferentemente LOINC 18842-5, resumen de alta), los códigos CIE "
               "de los Condition (sistemas icd-10, icd-10-cm o icd-9-cm), el sexo y la edad del Patient, y la estancia, el "
               "tipo de ingreso, la procedencia, el destino y el servicio del Encounter. Lo que falta se imputa como en el "
               "entrenamiento.")
    ejemplo = interoperabilidad.bundle_desde_tabla(ejemplos())
    st.download_button("Descargar un Bundle FHIR de ejemplo (las 10 historias inventadas)",
                       json.dumps(ejemplo, ensure_ascii=False, indent=1).encode("utf-8"), "historias_demo_fhir.json",
                       "application/fhir+json", on_click="ignore")
    archivo = st.file_uploader(f"Bundle FHIR R4 (JSON, hasta {st.get_option('server.maxUploadSize')} MB)", type=["json"], key="f_fhir")
    reemplazar = st.checkbox("Reemplazar las historias clínicas que ya existan", key="f_fhir_reemplazar")
    if st.button("Leer y procesar el Bundle", type="primary", disabled=archivo is None):
        try:
            eps, informe = interoperabilidad.leer_fhir(archivo.getvalue())
            st.session_state["res_fhir"] = _guardar_importadas(det, eps, "fhir", reemplazar) | {"informe": informe}
        except interoperabilidad.ErrorInteroperabilidad as e:
            st.session_state["res_fhir"] = {"error": str(e)}
    res = st.session_state.get("res_fhir")
    if res:
        if res.get("informe"):
            i = res["informe"]
            st.write(f"Recursos leídos: {i['recursos']} · hospitalizaciones: {i['hospitalizaciones']} · con texto de epicrisis: "
                     f"{i['con_texto']} (resumen de alta LOINC 18842-5: {i['con_resumen_alta_loinc']}) · con códigos CIE: "
                     f"{i['con_codigos_cie']}.")
            if i["sin_texto"]:
                st.warning("Sin texto de epicrisis, no se procesan: " + diseno.plano(", ".join(i["sin_texto"][:20])))
        _mostrar_importadas(res)


def _base_demo():
    """Base SQLite inventada (tabla “historias”) con las 10 historias de ejemplo y 100 al azar."""
    ruta = dir_datos() / "historias_demo.sqlite"
    _, eps = modelo_demo.epicrisis_al_azar(semilla=modelo_demo.SEMILLA + 7)
    azar = pd.DataFrame([{"id_epicrisis": e.id_epicrisis.replace("AZAR", "BD"), "texto": e.texto} | e.variables for e in eps])
    tabla = pd.concat([ejemplos(), azar], ignore_index=True)
    return interoperabilidad.crear_base_demo(ruta, tabla)


def formulario_base(det):
    st.caption("Consulta de solo lectura a la base de datos de historias clínicas. La consulta devuelve las columnas del "
               "contrato (id_epicrisis, texto, las variables, codigos_cie y version_cie), renombradas con AS si hace falta. "
               "SQLite se abre en solo lectura; PostgreSQL, SQL Server, Oracle o MySQL se conectan con una URL de SQLAlchemy "
               "y el controlador del motor instalado.")
    if modo_servidor():
        st.info("En el servidor de demostración solo se consulta la base inventada de demostración (tabla “historias”, con "
                "las 10 historias de ejemplo y 100 al azar).")
        url = str(_base_demo())
        st.text_input("Base de datos", value="Base inventada de demostración (SQLite)", disabled=True)
    else:
        if st.button("Crear la base inventada de demostración"):
            st.session_state["f_bd_url"] = str(_base_demo())
        url = st.text_input("Archivo SQLite o URL de SQLAlchemy", key="f_bd_url",
                            placeholder="C:/datos/historias.sqlite  o  postgresql+psycopg://usuario@servidor/base")
    consulta = st.text_area("Consulta SQL (solo SELECT)", value="SELECT * FROM historias", key="f_bd_sql", height=90)
    limite = st.number_input("Máximo de historias", 1, 5000, 200, step=50, key="f_bd_lim")
    reemplazar = st.checkbox("Reemplazar las historias clínicas que ya existan", key="f_bd_reemplazar")
    if st.button("Consultar y procesar", type="primary", disabled=not url):
        try:
            eps = interoperabilidad.leer_base(url, consulta, int(limite))
            st.session_state["res_bd"] = _guardar_importadas(det, eps, "base", reemplazar)
        except interoperabilidad.ErrorInteroperabilidad as e:
            st.session_state["res_bd"] = {"error": str(e)}
    if st.session_state.get("res_bd"):
        _mostrar_importadas(st.session_state["res_bd"])


def tabla_detecciones():
    with almacen.conexion() as con:
        t = almacen.detecciones(con)
    if t.empty:
        st.info("Aún no hay historias clínicas procesadas.")
        return
    t["codigos"] = t.codigos_evento.map(lambda l: "; ".join(c["codigo"] for c in l if c["es_evento"]) or "ninguno")
    t["propuesto"] = t.eventos_anexo02.map(lambda l: "; ".join(f"{e['id_ev']} · {catalogo.nombre(e['id_ev'])}" for e in l))
    t["revision"] = t.cierre.map({"con_eventos": "Cerrada con eventos", "sin_eventos": "Cerrada sin eventos"}).fillna("Pendiente")
    vista = t.assign(cola=t.cola.map(lambda c: COLA_TEXTO.get(c, c)))[["id_epicrisis", "probabilidad", "cola", "propuesto", "codigos",
                                                                     "n_eventos", "origen", "fecha_hora"]]
    st.dataframe(vista, hide_index=True, width="stretch", column_config={
        "id_epicrisis": "Historia clínica", "probabilidad": st.column_config.NumberColumn("Probabilidad", format="%.3f"),
        "cola": "Codificación CIE del alta", "propuesto": "Evento identificado (Anexo N.° 02)", "codigos": "Códigos CIE de evento",
        "n_eventos": "ERSP confirmados", "origen": "Origen", "fecha_hora": "Fecha y hora"})
    salida = t.drop(columns=["codigos_evento", "codigos", "revision", "motivo_cierre"]).assign(
        eventos_anexo02=t.eventos_anexo02.map(lambda l: "; ".join(str(e["id_ev"]) for e in l)))
    st.download_button("Descargar las detecciones (CSV, sin texto)", salida.to_csv(index=False).encode("utf-8-sig"),
                       "detecciones.csv", "text/csv", on_click="ignore")


# ---------------------------------------------------------------- 2. revisión
def tab_revision():
    st.markdown("##### Registro detallado con el manual de anotación v2")
    st.caption("El revisor decide con los tres criterios del manual de anotación v2: daño de gravedad E o mayor (D1), "
               "asociación con la atención con nexo C3 o C4, resolviendo antes el deslinde con la enfermedad de base (D2), "
               "y carácter no intencional (D3). Luego tipifica el evento con el Anexo N.° 02 (num. 19.5), el proceso "
               "(num. 19.6) y el servicio (num. 19.7). Una historia clínica puede tener varios eventos.")
    with almacen.conexion() as con:
        t = almacen.detecciones(con)
    colas = st.multiselect("Colas", list(contrato.COLAS.values()), default=[contrato.COLAS["sin_codigo"]], key="rev_colas",
                           format_func=lambda c: COLA_TEXTO.get(c, c))
    pendientes = st.toggle("Solo casos sin cerrar", value=True, key="rev_pend")
    if not t.empty:
        t = t[t.cola.isin(colas)]
        if pendientes:
            t = t[t.cierre.isna()]
    if t.empty:
        st.info("No hay historias clínicas en las colas elegidas.")
        mostrar_dudosos()
        return
    prob = dict(zip(t.id_epicrisis, t.probabilidad))
    if st.session_state.get("rev_sel") not in prob:
        st.session_state["rev_sel"] = t.id_epicrisis.iloc[0]
    sel = st.selectbox("Historia clínica", list(prob), format_func=lambda i: f"{i} · probabilidad {prob[i]:.3f}", key="rev_sel",
                       on_change=_reset_evento)
    with almacen.conexion() as con:
        ep = almacen.epicrisis(con, sel)
        evs = almacen.eventos(con, ("confirmado", "dudoso"), sel)
    fila = t[t.id_epicrisis == sel].iloc[0]
    izq, der = st.columns([1.05, 1])
    with izq:
        st.markdown(f"**{diseno.plano(sel)}** · probabilidad {fila.probabilidad:.3f} · {fila.cola}")
        with st.container(height=560, border=True):
            st.html(diseno.texto_clinico(ep["texto"]))
        with st.expander("Datos de la hospitalización y códigos (solo lectura)"):
            v = {contrato.ETIQUETAS[k]: x for k, x in ep["variables"].items() if not contrato.vacio(x)}
            st.write(v or "Sin variables registradas.")
            st.write("Códigos CIE: " + (diseno.plano("; ".join(ep["codigos_cie"])) or "ninguno"))
            for c in fila.codigos_evento:
                st.caption(f"{diseno.plano(c['codigo'])}: {c['motivo']}" + (f" · sugiere {catalogo.etiqueta(c['id_ev_sugerido'])}" if c.get("id_ev_sugerido") else ""))
    cerrado = isinstance(fila.cierre, str)
    with der:
        if cerrado:
            st.info("El caso está cerrado: para registrar o anular eventos, primero se reabre (abajo).")
        else:
            formulario_evento(ep, fila)
        eventos_del_caso(evs, cerrado)
        cierre_del_caso(sel, fila, evs)
    mostrar_dudosos()


def formulario_evento(ep, fila):
    sugeridos = [c["id_ev_sugerido"] for c in fila.codigos_evento if c.get("id_ev_sugerido")]
    ids = catalogo.eventos().sort_values(["nat", "nombre_oficial"]).index.tolist()
    if st.session_state.get("ev_idev") not in ids:          # sin sugerencia, queda vacío: el revisor debe elegirlo
        st.session_state["ev_idev"] = sugeridos[0] if sugeridos else None
    st.session_state.setdefault("ev_fecha", date.today())
    with st.form("f_evento"):
        st.markdown("**Registrar un evento**")
        st.text_area("Cita ancla: frase literal del texto que contiene el daño (§4.1)", key="ev_cita", height=90)
        st.selectbox("D1 · Gravedad (escala NCC MERP/IHI; se anota E o mayor)", list(revision.GRAVEDADES),
                     format_func=revision.GRAVEDADES.get, key="ev_grav")
        st.radio("D2b · Deslinde con la enfermedad de base (se resuelve primero)", list(revision.D2B),
                 format_func=revision.D2B.get, key="ev_d2b")
        st.radio("D2a · Nexo con la atención", list(revision.NEXOS), format_func=revision.NEXOS.get, key="ev_nexo", horizontal=True)
        st.caption("Si el nexo es C3, se marcan las tres condiciones de la Vía B:")
        c = st.columns(3)
        for i, nombre in enumerate(revision.VIA_B):
            c[i].checkbox(nombre, key=f"ev_vb{i}")
        st.radio("D3 · ¿El daño era el fin buscado o parte constitutiva del plan documentado?", ["No", "Sí"], key="ev_d3", horizontal=True)
        st.radio("Categoría ERSP", list(revision.ERSP), format_func=revision.ERSP.get, key="ev_ersp", horizontal=True)
        with st.expander("Solo si es evento centinela"):
            st.caption("El evento centinela pasa siempre a adjudicación (manual, §5).")
            st.selectbox("Criterio", [""] + list(revision.CRITERIOS_EC), format_func=lambda k: revision.CRITERIOS_EC.get(k, "Sin elegir"), key="ev_crit")
            st.text_area("Cita literal del desenlace", key="ev_cdes", height=70)
            st.caption("Para EC-2 y EC-3, los cuatro elementos del art. 5.4:")
            c = st.columns(2)
            for i, nombre in enumerate(revision.ELEMENTOS_54):
                c[i % 2].checkbox(nombre, key=f"ev_e{i}")
        st.selectbox("Id. de Evento del Anexo N.° 02 (num. 19.5)", ids, format_func=catalogo.etiqueta, key="ev_idev",
                     index=None, placeholder="Evento del Anexo N.° 02 (se puede escribir el número o el nombre)")
        c1, c2 = st.columns(2)
        c1.selectbox("Proceso (num. 19.6)", catalogo.LISTA_PROCESOS, key="ev_proc",
                     help="Asistenciales: " + ", ".join(catalogo.PROCESOS["Asistenciales"]) + ". No asistenciales: "
                          + ", ".join(catalogo.PROCESOS["No asistenciales"]) + ".")
        c2.text_input("Departamento y/o servicio (num. 19.7)", key="ev_serv")
        c1.date_input("Fecha de registro del ERSP", key="ev_fecha", format="DD/MM/YYYY")
        c2.checkbox("Dudoso: pasa a adjudicación", key="ev_dudoso")
        c2.selectbox("Motivo de la duda", [""] + revision.MOTIVOS_DUDOSO, key="ev_motivo")
        st.text_input("Nota (opcional)", key="ev_nota")
        st.form_submit_button("Registrar el evento", type="primary", on_click=_registrar_evento,
                              args=(ep["id_epicrisis"], ep["texto"], ep["origen"]))
    res = st.session_state.pop("ev_resultado", None)
    if res and res[0] == "error":
        st.error("El evento no se registró:\n\n" + "\n".join(f"- {e}" for e in res[1]))
    elif res:
        st.success(res[1])


def eventos_del_caso(evs, cerrado=False):
    if evs.empty:
        return
    st.markdown("**Eventos registrados en esta historia clínica**")
    for f in evs.itertuples():
        c1, c2 = st.columns([5, 1])
        c1.write(f"{f.id}. {catalogo.etiqueta(f.id_ev)} · gravedad {f.gravedad} · {f.nexo} · {f.ersp} · {f.proceso} · "
                 f"{diseno.plano(f.servicio)} · confianza {f.confianza} · {f.estado}")
        c2.button("Anular", key=f"anular_{f.id}", on_click=_estado_evento, args=(f.id, "descartado"), disabled=cerrado)


def cierre_del_caso(sel, fila, evs):
    st.markdown("**Cierre del caso**")
    if isinstance(fila.cierre, str):
        motivo = revision.MOTIVOS_SIN_EVENTO.get(fila.motivo_cierre) if isinstance(fila.motivo_cierre, str) else None
        st.info(f"Caso cerrado: {'con eventos' if fila.cierre == 'con_eventos' else 'sin eventos'}"
                + (f". Motivo: {motivo}." if motivo else "."))
        st.button("Reabrir el caso", on_click=_reabrir, args=(sel,))
        return
    c1, c2 = st.columns(2)
    c1.button("Cerrar con eventos", on_click=_cerrar, args=(sel, "con_eventos"), disabled=evs.empty, width="stretch")
    c2.selectbox("Motivo del cierre sin eventos", [""] + list(revision.MOTIVOS_SIN_EVENTO), key="rev_motivo",
                 format_func=lambda k: revision.MOTIVOS_SIN_EVENTO.get(k, "Sin elegir"))
    confirma = c2.checkbox("Leí el texto completo y no hay ningún evento anotable", key="rev_confirma")
    c2.button("Cerrar sin eventos", on_click=_cerrar, args=(sel, "sin_eventos"), width="stretch",
              disabled=not confirma or not evs.empty or not st.session_state.get("rev_motivo"))


def mostrar_dudosos():
    with almacen.conexion() as con:
        d = almacen.eventos(con, ("dudoso",))
    if d.empty:
        return
    st.markdown("##### Eventos por adjudicar (dudosos y centinelas)")
    st.caption("La adjudicación queda en la bitácora con el nombre del revisor.")
    for f in d.itertuples():
        c1, c2, c3 = st.columns([5, 1, 1])
        motivo = f.motivo_dudoso or ("evento centinela" if f.ersp == "EC" else "sin motivo")
        c1.write(f"{f.id}. {diseno.plano(f.id_epicrisis)} · {catalogo.etiqueta(f.id_ev)} · motivo: {motivo}")
        c2.button("Confirmar", key=f"conf_{f.id}", on_click=_estado_evento, args=(f.id, "confirmado"))
        c3.button("Descartar", key=f"desc_{f.id}", on_click=_estado_evento, args=(f.id, "descartado"))


# ---------------------------------------------------------------- 3. priorización
def tab_priorizacion():
    st.html(diseno.encabezado(
        "Etapa 3 de 5", "Priorizar con la Matriz de Priorización GEMSES (Directiva N.° 7-OGCyH-ESSALUD-2020)",
        "Agrupa los ERSP confirmados por proceso e Id. de Evento (num. 19.9 y 19.11 a), hace el corte de 15 días "
        "(num. 19.10), calcula la Matriz según el num. 19.11 y el Anexo N.° 03, y asigna el nivel de gestión "
        "(num. 19.12) y el comité (num. 19.13).", "etapa_priorizar"))
    c1, c2, c3 = st.columns(3)
    fecha = c1.date_input("Fecha de corte", value=date.today(), key="m_fecha", format="DD/MM/YYYY")
    nivel = c2.selectbox("Nivel de la IPRESS", list(gemses.NIVELES_IPRESS), index=2, format_func=gemses.NIVELES_IPRESS.get, key="m_nivel")
    proceso = c3.selectbox("Proceso", ["Todos"] + catalogo.LISTA_PROCESOS, key="m_proceso")
    with almacen.conexion() as con:
        ev = almacen.eventos(con)
        imp_usuario = almacen.impactos_usuario(con)
    if ev.empty:
        st.info("Aún no hay ERSP confirmados. Se confirman en “2 · Validar” o, con datos inventados, con “Cargar la "
                "demostración completa”.")
        return None
    try:
        imp_anexo, info = catalogo.impactos()
    except ValueError as e:
        imp_anexo, info = None, {"fuente": None}
        st.error(f"El CSV de impactos no es válido: {e}")
    if imp_anexo is not None:
        impactos = imp_anexo
        st.success(f"Impactos C, D, E y F: {info['fuente']} · {info['eventos']} eventos · SHA-256 {info['sha256'][:12]}…"
                   + (f" · {info['fuera_de_escala']} evento(s) con valores fuera de la escala del num. 19.11 b" if info["fuera_de_escala"] else ""))
    else:
        impactos = imp_usuario
        editor_impactos(ev, fecha, imp_usuario)
    m = gemses.calcular(ev, impactos, fecha, nivel, None if proceso == "Todos" else proceso)
    ini_p, fin = m.periodo
    ini_s, _ = m.semestre
    st.caption(f"Periodo de corte: del {(ini_p + pd.Timedelta(days=1)):%d/%m/%Y} al {fin:%d/%m/%Y} · semestre: del "
               f"{(ini_s + pd.Timedelta(days=1)):%d/%m/%Y} al {fin:%d/%m/%Y}")
    for a in m.avisos:
        st.warning(a)
    if m.tabla.empty:
        return m
    if m.percentiles:
        c = st.container(key="cifras_matriz").columns(4)
        c[0].metric("Grupos con impacto", int(m.tabla.J.notna().sum()))
        for i, k in enumerate(("P25", "P50", "P75"), start=1):
            c[i].metric(f"{k} de J", f"{m.percentiles[k]:.2f}")
    nombres = catalogo.eventos().nombre_oficial
    vista = gemses.anexo03(m.tabla, nombres)
    estilo = vista.style.apply(lambda f: [f"background-color: {COLOR_NIVEL.get(f['Nivel de gestión'], '')}"] * len(f), axis=1)
    e = gemses.ENCABEZADOS_ANEXO03
    formatos = {e["A"]: "%d", e["B"]: "%.4f", e["C"]: "%d", e["D"]: "%d", e["E"]: "%d", e["F"]: "%d", e["G"]: "%.2f",
                e["H"]: "%.4f", e["I"]: "%.4f", e["J"]: "%.2f"}
    st.dataframe(estilo, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format=f) for c, f in formatos.items()})
    st.caption("Regla de niveles, a criterio del autor: J > P75 → Nivel III; P50 < J ≤ P75 → Nivel II; J ≤ P50 → Nivel I.")
    c1, c2 = st.columns(2)
    c1.download_button("Descargar la Matriz (CSV)", vista.to_csv(index=False).encode("utf-8-sig"), "matriz_anexo03.csv",
                       "text/csv", on_click="ignore")
    xlsx = io.BytesIO()
    vista.to_excel(xlsx, index=False, sheet_name="Matriz Anexo 03")
    c2.download_button("Descargar la Matriz (Excel)", xlsx.getvalue(), "matriz_anexo03.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore")
    if imp_anexo is not None:
        with st.expander("Análisis de sensibilidad: impacto impreso en el Anexo N.° 02"):
            s = gemses.sensibilidad(ev, imp_anexo, fecha, nivel, None if proceso == "Todos" else proceso)
            st.caption("Recalcula la Matriz con el “Impacto” impreso en el Anexo N.° 02 en lugar de la suma ponderada del num. 19.11 d.")
            n = st.column_config.NumberColumn
            st.dataframe(s, hide_index=True, width="stretch", column_config={
                "proceso": "Proceso", "id_ev": "Id. Evento", "G_19_11": n("G (num. 19.11 d)", format="%.2f"),
                "J_19_11": n("J (num. 19.11 d)", format="%.2f"), "nivel_19_11": "Nivel (num. 19.11 d)",
                "G_impreso": n("G impreso", format="%.2f"), "J_impreso": n("J con el impreso", format="%.2f"),
                "nivel_impreso": "Nivel con el impreso", "cambia_nivel": st.column_config.CheckboxColumn("Cambia de nivel")})
            st.write(f"Grupos que cambian de nivel: {int(s.cambia_nivel.sum())} de {len(s)}.")
    with st.expander("Criterios aplicados donde la Directiva no resuelve o no coincide con sus anexos"):
        st.markdown(CRITERIOS)
    st.caption("El plan de acción de cada grupo se registra en “4 · Gestionar”.")
    return m


def editor_impactos(ev, fecha, imp_usuario):
    st.warning("No hay tabla de impactos del Anexo N.° 02 configurada (PROTOTIPO_IMPACTOS_CSV). Valore los cuatro impactos de "
               "cada evento con la escala del num. 19.11 b (9, 6, 3, 1, 0); la valoración queda registrada como del usuario.")
    _, ini_s, fin = gemses.ventanas(fecha)
    fechas = pd.to_datetime(ev.fecha)
    ids = sorted(set(ev.loc[(fechas > ini_s) & (fechas <= fin), "id_ev"].astype(int)))
    base = pd.DataFrame(index=pd.Index(ids, name="id_ev"), columns=["C", "D", "E", "F"], dtype="Int64")
    if imp_usuario is not None:
        base.update(imp_usuario)
    base.insert(0, "evento", [catalogo.etiqueta(i) for i in ids])
    opciones = [9, 6, 3, 1, 0]
    editado = st.data_editor(base, key="editor_impactos", disabled=["evento"], width="stretch", column_config={
        k: st.column_config.SelectboxColumn(f"{k}. {catalogo.DIMENSIONES[k]}", options=opciones) for k in "CDEF"})
    st.button("Guardar la valoración", on_click=_guardar_impactos, args=(editado.drop(columns="evento"),))


CRITERIOS = """
1) A criterio del autor, se aplica el texto del num. 19.11 a y f, que dice “entre”, y no la fórmula impresa en el Anexo N.° 03
   (“B= (A+Σa)” e “I= H + Σh”). Es decir, B = A / ΣA e I = H / ΣH.
2) El num. 19.11 a pone las dos sumatorias en una oración que termina “en el último semestre, en el mismo proceso donde se
   identificó el ERSP”, de lo cual se deriva que esa ventana se aplica a las dos. A criterio del autor, el semestre son los
   6 meses que terminan en la fecha de corte y el periodo de corte, los 15 días que terminan en ella.
3) Del num. 19.10 (“de los ERSP Notificados en dicho periodo”) se deriva que las filas son los grupos de proceso e Id. de
   Evento con al menos un ERSP en el periodo de corte, mientras que A y ΣA cuentan todo el semestre.
4) El num. 19.12 no dice cómo se asignan los valores que caen entre percentiles. A criterio del autor, se usa la regla
   J > P75 → Nivel III, P50 < J ≤ P75 → Nivel II y J ≤ P50 → Nivel I, con percentiles por interpolación lineal. Con pocos
   grupos, la aplicación avisa.
5) A criterio del autor, ΣH y los percentiles se calculan sobre las filas que se muestran, sean de todos los procesos o de uno.
6) Se usan los nombres del num. 19.12 (“Servicio y/o Departamentos” y “Director de la IPRESS”), aunque el Anexo N.° 03 dice
   “Departamentos” y “Director del establecimiento” y llama “Nivel de Riesgo” al valor de riesgo del num. 19.11 e.
7) Del num. 19.11 d, que define el impacto como “la sumatoria de todas las ponderaciones obtenidas”, se deriva que G es la
   suma ponderada de C, D, E y F, fórmula que el Anexo N.° 03 imprime como “G=(cx0.4)+(dx0.20)+(ex0.15)+(fx0.25)”. El
   “Impacto” impreso en el Anexo N.° 02 no coincide con esa suma en 230 de los 231 eventos,
   por lo que solo se usa en el análisis de sensibilidad. A criterio del autor, el evento con valores fuera de la escala
   9, 6, 3, 1 y 0 se calcula con la suma ponderada de esos valores, tal como están impresos.
8) A criterio del autor, al igual que en el plan de tesis, la Matriz se aplica a los ERSP que confirma la revisión, aunque los
   num. 19.9 y 19.10 hablan de los ERSP “Notificados”.
"""


# ---------------------------------------------------------------- 4. acerca del sistema
PRIVACIDAD_LOCAL = ("la aplicación corre solo en esta máquina, el modelo entrenado con MIMIC-IV no se publica y la "
                    "bitácora no guarda texto.")
PRIVACIDAD_SERVIDOR = ("esta copia corre en un servidor, detrás de una contraseña de acceso. Solo abre el modelo de "
                       "demostración y sus versiones aprendidas, y está pensada para usarse con historias clínicas inventadas. El "
                       "modelo entrenado con MIMIC-IV no se publica ni se abre aquí, y la bitácora no guarda texto.")

def tab_acerca(det):
    st.html(diseno.encabezado("Alcance, modelos y gobernanza", "Acerca del prototipo",
                              "Qué hace el sistema, con qué modelos trabaja y qué queda siempre a cargo de una persona."))
    st.markdown("""
El sistema cierra el ciclo de los eventos adversos de la historia clínica:
1) Identificar: lee la historia clínica (la epicrisis, 18 variables de la hospitalización y los códigos del alta de la
   Clasificación Internacional de Enfermedades, CIE-9 o CIE-10), marca las que probablemente tienen un evento adverso y propone
   el Id. de Evento del Anexo N.° 02 de la Directiva N.° 7-OGCyH-ESSALUD-2020.
2) Validar: una persona confirma o no confirma cada evento, con el motivo.
3) Priorizar: los eventos relacionados con la seguridad del paciente (ERSP) que se confirmaron entran a la Matriz de
   Priorización del modelo de Gestión Moderna de los Servicios de Salud (GEMSES) (num. 19.9 a 19.13).
4) Gestionar: el plan de acción de cada grupo (Anexo N.° 04), con los plazos de los num. 21.3 y 21.6.
5) Verificar: si el evento reaparece en el trimestre siguiente, la gestión no fue efectiva; y la tendencia se proyecta a 3,
   6 y 12 meses en el escenario sin intervención.

Relación con la tesis:
1) Las etapas 1 a 3 corresponden a los tres pasos de la solución de la tesis: detección, revisión y priorización. La tesis
   evaluó los dos primeros con sus hipótesis y aplicó el tercero en forma exploratoria. Las etapas 4 y 5 y el aprendizaje por
   tandas se agregaron en el prototipo y la tesis no los evaluó.
2) El informe final describe la versión del prototipo del 11 de noviembre de 2026, que tiene los tres primeros pasos. Esta
   versión es posterior.
3) Las 331\u00a0793 epicrisis de MIMIC-IV (versión IV de Medical Information Mart for Intensive Care), que son la población de la
   tesis, no están en la demostración. Su acuerdo de uso no permite compartir el acceso a esos datos (PhysioNet, cláusula 3).
   Por ello, la demostración usa solo historias clínicas inventadas, y sus cifras no son resultados de la tesis.
4) Se calcula la probabilidad de cada historia clínica que se carga y cumple el contrato de entrada. Pasan a la validación
   las que alcanzan el corte de 0.5 y las que traen un código CIE-10 con un solo Id. de Evento equivalente del Anexo N.° 02.
   De las historias de práctica pasa también una muestra al azar de las no marcadas. En la solución de la tesis, a la cola de
   lectura pasan solo las marcadas que no tienen ningún código CIE de evento.

Interoperabilidad: recibe historias clínicas en HL7 FHIR R4, un estándar de intercambio de datos clínicos (Bundle con Encounter,
Patient, Condition, DocumentReference o Composition y MedicationRequest). También las recibe en CSV, un archivo de texto con las
columnas separadas por comas, o desde una base de datos por consulta de solo lectura. Entrega los ERSP confirmados como recursos
FHIR AdverseEvent. Usa la CIE-10 o la CIE-9 para los diagnósticos y, para el resumen de alta, el código 18842-5 de LOINC, un
catálogo internacional de exámenes y documentos clínicos. El Id. de Evento del Anexo N.° 02 va como código de un sistema local,
porque no tiene un identificador oficial en la web.

Modelos: el de la tesis lee epicrisis en inglés (MIMIC-IV) y solo da el puntaje con que se marca la epicrisis. El de
demostración lee historias clínicas inventadas en español y lo acompaña un segundo modelo, también entrenado con historias
inventadas, que propone el Id. de Evento; ninguno de los dos tiene validación clínica.

Aprendizaje por tandas: los dos modelos de demostración pueden aprender de lo que se decide en “2 · Validar”. No cambian solos.
Se entrena una versión candidata, se compara con la que está en uso en 400 historias inventadas que ninguna usó para aprender, y
una persona la aprueba o la rechaza. El modelo de la tesis no cambia por esta vía.

Gobernanza del modelo:
1) Validación clínica: ningún modelo la tiene. La tesis evaluó el modelo adoptado con una revisión ciega de un solo
   evaluador, que no es una validación clínica independiente.
2) Privacidad: {privacidad}
3) Supervisión humana: ningún evento entra a la Matriz sin la decisión de una persona en “2 · Validar”, salvo el historial
   inventado de la demostración. El sistema propone; no notifica ni decide.
4) Auditoría: la bitácora registra, con su fecha, las cargas, las detecciones con la huella del modelo, las decisiones con el
   revisor, los planes, los cambios de versión del modelo y los borrados. Cada reemplazo de una historia clínica queda con el
   número de eventos y de cierres que se borraron.
5) Cambios del modelo: cada versión conserva sus ejemplos, su comparación y el nombre de quien la decidió, y se puede volver a
   una que ya estuvo en uso. Las agencias reguladoras de los Estados Unidos, Canadá y el Reino Unido proponen, en el principio
   10 de sus buenas prácticas de aprendizaje automático para dispositivos médicos (GOV.UK, 2021), seguir el desempeño del modelo
   y controlar los riesgos de volver a entrenarlo. El prototipo es una demostración académica, y no se afirma que cumpla esos
   principios.

El sistema no muestra términos, coeficientes ni resaltados del modelo, solo envía consultas de lectura a las bases de historias
clínicas y no notifica a nadie.
""".replace("{privacidad}", PRIVACIDAD_SERVIDOR if modo_servidor() else PRIVACIDAD_LOCAL))
    if det is not None:
        with st.expander("Ficha del modelo"):
            st.json({k: v for k, v in det.ficha.items() if k != "procedencia"} | {"sha256_calculado": det.sha256})
    with st.expander("Bitácora (últimas 100 acciones)"):
        with almacen.conexion() as con:
            st.dataframe(almacen.bitacora(con, 100), hide_index=True, width="stretch")
    with st.expander("Autoría de las imágenes y licencia de las tipografías"):
        st.html(diseno.creditos())


# ---------------------------------------------------------------- página
det, error = obtener_detector()
barra_lateral(det, error)
texto_aviso = diseno.texto_aviso(modo_servidor(), det is not None and det.es_demo)
if texto_aviso:
    st.html(diseno.aviso(texto_aviso))


def _texto_de(id_epicrisis):
    with almacen.conexion() as con:
        return almacen.epicrisis(con, id_epicrisis)


datos = vistas_ciclo.leer_datos()
ti, t0, t1, t2, t3, t4, t5, tap, t6 = st.tabs(diseno.PESTANAS)
with ti:
    vistas_ciclo.tab_inicio(datos, _cargar_todo_demo if det is not None and det.es_demo else None)
with t0:
    vistas_ciclo.tab_tablero(datos)
with t1:
    tab_deteccion(det)
with t2:
    vistas_ciclo.tab_validar(det, _texto_de, tab_revision)
with t3:
    matriz = tab_priorizacion()
with t4:
    vistas_ciclo.tab_gestionar(matriz)
with t5:
    vistas_ciclo.tab_verificar()
with tap:
    vista_aprendizaje.tab_aprendizaje(det, error)
with t6:
    tab_acerca(det)
st.html(diseno.pie())
