# -*- coding: utf-8 -*-
"""
VISTAS DEL CICLO DE GESTIÓN (Streamlit): portada, tablero, validación de los eventos identificados, gestión con planes de
acción y verificación con proyección. Las llama prototipo/app.py; el cálculo está en almacen.py y ciclo.py, y el aspecto,
en diseno.py.
"""
import io
import json
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from . import almacen, aprendizaje, catalogo, ciclo, diseno, gemses, interoperabilidad, revision

MOTIVOS_NO = [*revision.MOTIVOS_SIN_EVENTO.values(), revision.MOTIVO_NINGUN_EVENTO, revision.MOTIVO_OTRO_EVENTO,
              revision.MOTIVO_NOTIFICADO, "Otro"]
FALLAS = (ValueError, almacen.BaseOcupada)               # una regla que no se cumple o la base ocupada: se muestra el mensaje
# Paleta GEMSES: esmeralda, oro, azul marino y aqua, los colores de marca. Las series van en orden fijo y pasaron el
# validador de la guía de visualización (separación mínima entre vecinos: ΔE 16.1 con daltonismo y 17.4 en visión
# normal). La naturaleza conserva su color aunque cambie el filtro; las que no están en la lista van como “Otras”.
ESMERALDA, ESMERALDA_CLARO, ORO, MARINO, GRIS = "#138A73", "#A9D8CC", "#C9A227", "#0A2A4A", "#9AA5A1"
SERIES = ["#138A73", "#C9A227", "#3A6EA5", "#1FAFC0", "#B5533C", "#8C6BB1"]
NATURALEZAS = ["Infección asociada", "Procedimiento", "Medicación", "Cuidado del paciente", "Dispositivo médico",
               "Sangre/hemoderivados"]
# Niveles de gestión del num. 19.12 con los colores que nombra la Directiva (Verde, Amarillo y Rojo), siempre con su
# rótulo escrito; y tintes claros para las filas de las tablas.
COLOR_NIVEL = {"I": "#138A73", "II": "#C9A227", "III": "#C0392B"}
TINTE = {"bien": "#DCEFEA", "atencion": "#F7EDCC", "grave": "#F5D9D3", "neutro": "#ECEFEE", "info": "#DCE6F0"}
TINTE_NIVEL = {"I": TINTE["bien"], "II": TINTE["atencion"], "III": TINTE["grave"]}
COLOR_ESTADO = {"Persiste": TINTE["grave"], "Apareció": TINTE["atencion"], "No reapareció": TINTE["bien"],
                "Sin casos recientes": TINTE["neutro"]}
COLOR_SEMAFORO = {"Vencido": TINTE["grave"], "Por vencer": TINTE["atencion"], "En plazo": TINTE["bien"],
                  "Gestionado": TINTE["info"]}
COLOR_RESULTADO = {"No efectivo": TINTE["grave"], "Plazo vencido": TINTE["grave"], "En observación": TINTE["atencion"],
                   "En ejecución": TINTE["neutro"], "Efectivo": TINTE["bien"]}

def _nombres():
    return catalogo.eventos().nombre_oficial.to_dict()


def _legible(grafico):
    """Ejes y leyendas en el gris del texto secundario de la página (contraste 6.3 sobre blanco)."""
    return grafico.configure_axis(labelColor="#55635E", titleColor="#55635E").configure_legend(
        labelColor="#0C2624", titleColor="#55635E")


def _nat(id_ev):
    try:
        return catalogo.eventos().loc[int(id_ev), "nat"].capitalize()
    except (KeyError, ValueError, TypeError):
        return "Sin tipificar"


def _etq(id_ev):
    if id_ev is None or pd.isna(id_ev):
        return "Por tipificar"
    return f"{int(id_ev)} · {catalogo.nombre(id_ev)}"


def _revisor():
    return (st.session_state.get("revisor") or "").strip() or "Sin nombre"


def _aviso(pestana):
    a = st.session_state.pop(f"aviso_{pestana}", None)
    if a:
        getattr(st, a[0])(a[1])


def _avisar(pestana, tipo, texto):
    """El aviso se muestra en la pestaña donde se hizo la acción."""
    st.session_state[f"aviso_{pestana}"] = (tipo, texto)


def leer_datos():
    with almacen.conexion() as con:
        return {"det": almacen.detecciones(con), "ide": almacen.identificados(con), "ev": almacen.eventos(con),
                "planes": almacen.planes(con)}


# ---------------------------------------------------------------- portada
def _plural(n, uno, varios):
    return uno if n == 1 else varios


def _del_periodo(ev, hoy, meses):
    """ERSP confirmados de los últimos meses, contados hasta hoy."""
    return ev[pd.to_datetime(ev.fecha) > hoy - pd.DateOffset(months=meses)] if not ev.empty else ev


def por_servicio(evp):
    """Una fila por servicio, de más a menos ERSP: (servicio, n, evento o eventos más frecuentes en texto)."""
    t = evp.assign(servicio=evp.servicio.str.upper())
    filas = []
    for s, n in t.servicio.value_counts().items():
        ids = t[t.servicio == s].id_ev.astype(int).value_counts()
        tope = int(ids.max())
        primeros = sorted(ids[ids == tope].index)
        if len(primeros) == 1:
            texto = f"Evento más frecuente: {_etq(primeros[0])} ({tope} de {n})."
        else:
            texto = f"Eventos más frecuentes, con {tope} cada uno: " + "; ".join(_etq(i) for i in primeros[:2]) + (
                "." if len(primeros) == 2 else f"; y {len(primeros) - 2} más.")
        filas.append((s, int(n), texto))
    return filas


def tab_inicio(d, cargar_demo=None):
    """Portada: qué hace el sistema, sus cinco etapas y los servicios. Los conteos salen de los mismos datos del tablero."""
    det, ide, ev, planes = d["det"], d["ide"], d["ev"], d["planes"]
    hoy = pd.Timestamp(date.today())
    hay = not (det.empty and ev.empty)
    evp = _del_periodo(ev, hoy, 12)
    pend = int((ide.estado == "pendiente").sum())
    with st.container(key="portada"):
        izq, der = st.columns([1.1, 1], gap="large", vertical_alignment="center")
        with izq:
            st.html(diseno.portada_texto(
                "Tesis de maestría · FIIS-UNI", "Eventos adversos en la historia clínica electrónica",
                "El sistema lee la historia clínica e identifica los posibles eventos adversos. Una persona confirma o no cada "
                "uno. Los confirmados se priorizan con la Matriz GEMSES, se gestionan con un plan de acción y se verifica si "
                "reaparecen."))
            if hay:
                st.html(diseno.botones([("Ver el tablero", "Tablero"), ("Validar los eventos", "2 · Validar")]))
                st.html(diseno.estado([
                    (len(det), _plural(len(det), "historia clínica analizada", "historias clínicas analizadas")),
                    (len(ide), _plural(len(ide), "evento identificado", "eventos identificados")),
                    (len(evp), _plural(len(evp), "ERSP confirmado en 12 meses", "ERSP confirmados en 12 meses"))]))
            elif cargar_demo:
                st.button("Cargar la demostración completa", key="inicio_demo", on_click=cargar_demo, type="primary",
                          help="Las 10 historias de ejemplo, 100 al azar y un historial inventado de 24 meses con planes de acción.")
                st.caption("Todo lo que se carga es inventado.")
            else:
                st.html(diseno.botones([("Identificar eventos", "1 · Identificar")]))
        with der:
            st.html(diseno.portada_foto())

    activos = int((planes.estado != "gestionado").sum()) if not planes.empty else 0
    pers, _ = ciclo.persistencia(ev, hoy)
    persisten = int((pers.estado == "Persiste").sum()) if not pers.empty else 0
    st.html(diseno.seccion("Las cinco etapas", "Las tres primeras corresponden a los pasos de la tesis. Cada tarjeta abre su "
                                               "etapa. ERSP: evento relacionado con la seguridad del paciente."))
    st.html(diseno.tarjetas_etapas([
        ("etapa_identificar", "Identificar", "Lee la historia clínica y marca las que probablemente tienen un evento adverso.",
         "1 · Identificar", len(ide) if hay else None, _plural(len(ide), "evento identificado", "eventos identificados")),
        ("etapa_validar", "Validar", "Una persona confirma o no confirma cada evento, con el motivo.",
         "2 · Validar", pend if hay else None, _plural(pend, "pendiente de validar", "pendientes de validar")),
        ("etapa_priorizar", "Priorizar", "Los ERSP confirmados entran a la Matriz de Priorización GEMSES.",
         "3 · Priorizar", len(evp) if hay else None, _plural(len(evp), "ERSP confirmado, 12 meses", "ERSP confirmados, 12 meses")),
        ("etapa_gestionar", "Gestionar", "Para cada grupo se registra un plan de acción, con responsables y plazos.",
         "4 · Gestionar", activos if hay else None, _plural(activos, "plan en ejecución", "planes en ejecución")),
        ("etapa_verificar", "Verificar", "Se comprueba si el evento reaparece y se proyecta la tendencia.",
         "5 · Verificar y proyectar", persisten if hay else None, _plural(persisten, "evento que persiste", "eventos que persisten"))]))
    if aprendizaje.disponible():
        st.html(diseno.franja("El modelo de demostración aprende por tandas", "Con lo que se valida se entrena una versión candidata, se "
                              "compara con la que está en uso y una persona decide si la reemplaza. La tesis no evaluó este aprendizaje.",
                              "Ver el aprendizaje", "Aprendizaje"))

    if evp.empty:
        st.html(diseno.seccion("Servicios", "Con ERSP confirmados, cada tarjeta muestra cuántos tuvo el servicio y el evento más "
                                            "frecuente." + diseno.nota_fotos()))
        st.html(diseno.tarjetas_servicios([(s, None, "", "") for s in diseno.SERVICIOS_DEMO]))
    else:
        filas = por_servicio(evp)
        resto = len(filas) - 8
        st.html(diseno.seccion("Servicios", "ERSP confirmados en los últimos 12 meses, según el servicio registrado."
                               + (" Incluye datos inventados de la demostración." if (evp.origen == "demo").any() else "")
                               + (f" Se muestran los 8 con más ERSP; hay {resto} más en el tablero." if resto > 0 else "")
                               + diseno.nota_fotos()))
        st.html(diseno.tarjetas_servicios([(s, n, _plural(n, "ERSP confirmado", "ERSP confirmados"), texto)
                                           for s, n, texto in filas[:8]]))


# ---------------------------------------------------------------- tablero
def _matriz_hoy(ev, hoy):
    """Matriz del Anexo N.° 03 con corte en la fecha de hoy, IPRESS de III Nivel y todos los procesos (los mismos valores
    por defecto de “3 · Priorizar”). None si no hay impactos del Anexo N.° 02 ni valoración del usuario."""
    try:
        imp, _ = catalogo.impactos()
    except ValueError:
        imp = None
    if imp is None:
        with almacen.conexion() as con:
            imp = almacen.impactos_usuario(con)
    if imp is None or ev.empty:
        return None
    return gemses.calcular(ev, imp, hoy.date(), "III")


def _matriz_en_tablero(ev, hoy):
    st.markdown("##### Matriz de Priorización GEMSES (Anexo N.° 03 de la Directiva N.° 7-OGCyH-ESSALUD-2020)")
    m = _matriz_hoy(ev, hoy)
    if m is None:
        st.info("La Matriz necesita los impactos del Anexo N.° 02. Sin esa tabla configurada, se valoran en “3 · Priorizar”.")
        return
    tabla = m.tabla.dropna(subset=["J"]) if not m.tabla.empty else m.tabla
    ini_p, fin = m.periodo
    st.caption(f"Corte del {(ini_p + pd.Timedelta(days=1)):%d/%m/%Y} al {fin:%d/%m/%Y} (num. 19.10), IPRESS de III Nivel y "
               "todos los procesos. Cada fila es un grupo de proceso e Id. de Evento; J es el índice de gestión × 100 "
               "(num. 19.11) y el nivel sale de los percentiles de J (num. 19.12). El detalle y los otros filtros están en "
               "“3 · Priorizar”.")
    if tabla.empty:
        st.info("No hay ERSP confirmados en el periodo de corte de 15 días que termina hoy.")
        return
    nombres = catalogo.eventos().nombre_oficial
    c = st.columns(3)
    for col, (nv, rot) in zip(c, (("III", "Nivel III · Rojo"), ("II", "Nivel II · Amarillo"), ("I", "Nivel I · Verde"))):
        n = int((tabla.nivel == nv).sum())
        col.html(diseno.nivel(rot, n, COLOR_NIVEL[nv]))
    g = tabla.assign(grupo=tabla.id_ev.astype(int).astype(str) + " · " + tabla.id_ev.map(nombres).fillna("").str.slice(0, 45)
                     + " (" + tabla.proceso.astype(str) + ")",
                     rotulo=tabla.nivel.map({"I": "Nivel I · Verde", "II": "Nivel II · Amarillo", "III": "Nivel III · Rojo"}))
    g = g[["grupo", "rotulo", "A", "G", "J", "responsable"]].sort_values("J", ascending=False)
    orden = g.grupo.tolist()
    barras = alt.Chart(g).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("J:Q", title="J. Nivel de gestión (I × 100)", stack=None, axis=alt.Axis(labelFlush=True)),
        y=alt.Y("grupo:N", sort=orden, title=None, axis=alt.Axis(labelLimit=420)),
        color=alt.Color("rotulo:N", title="Nivel de gestión", legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Nivel III · Rojo", "Nivel II · Amarillo", "Nivel I · Verde"],
                                        range=[COLOR_NIVEL["III"], COLOR_NIVEL["II"], COLOR_NIVEL["I"]])),
        tooltip=[alt.Tooltip("grupo:N", title="Grupo"), alt.Tooltip("A:Q", title="A. Frecuencia"),
                 alt.Tooltip("G:Q", title="G. Impacto", format=".2f"), alt.Tooltip("J:Q", title="J", format=".2f"),
                 alt.Tooltip("rotulo:N", title="Nivel"), alt.Tooltip("responsable:N", title="Responsable")])
    capas = [barras, alt.Chart(g).mark_text(align="left", dx=3, color="#0C2624").encode(
        x="J:Q", y=alt.Y("grupo:N", sort=orden), text=alt.Text("J:Q", format=".1f"))]
    for k in ("P50", "P75"):
        if m.percentiles and m.percentiles.get(k) is not None:
            capas.append(alt.Chart(pd.DataFrame({"x": [m.percentiles[k]], "k": [k]})).mark_rule(
                color="#5B6B66", strokeDash=[4, 3]).encode(x="x:Q", tooltip=[alt.Tooltip("k:N", title="Percentil"),
                                                                            alt.Tooltip("x:Q", title="J", format=".2f")]))
    st.container(border=True, key="panel_matriz").altair_chart(
        _legible(alt.layer(*capas).properties(height=max(160, 42 * len(g)))).configure_axisY(labelOverlap=False, labelFontSize=12),
        width="stretch")
    vista = gemses.anexo03(tabla, nombres)
    e = gemses.ENCABEZADOS_ANEXO03
    cols = [c for c in (e["id_ev"], e["evento"], e["proceso"], e["A"], e["G"], e["J"], e["nivel"], e["color"],
                        e["responsable"]) if c in vista.columns]
    vista = vista[cols].sort_values(e["J"], ascending=False)
    st.dataframe(vista.style.apply(lambda f: [f"background-color: {TINTE_NIVEL.get(f[e['nivel']], '')}"] * len(f), axis=1),
                 hide_index=True, width="stretch", column_config={
                     e["G"]: st.column_config.NumberColumn(e["G"], format="%.2f"),
                     e["J"]: st.column_config.NumberColumn(e["J"], format="%.2f")})
    if m.percentiles:
        st.caption("Líneas discontinuas: P50 y P75 de J. Regla de niveles: J > P75 → Nivel III; P50 < J ≤ P75 → Nivel II; "
                   "J ≤ P50 → Nivel I (criterio 4 de “3 · Priorizar”).")
    for a in m.avisos:
        st.caption(a)


def tab_tablero(d):
    st.html(diseno.encabezado(
        "El ciclo en una sola vista", "Tablero de eventos adversos identificados",
        "Resume el ciclo completo: identificar en la historia clínica, validar, priorizar con la Matriz, gestionar con "
        "el plan de acción y verificar si el evento sigue apareciendo. Los ERSP confirmados incluyen los que se "
        "validaron aquí y, en la demostración, el historial inventado."))
    det, ide, ev, planes = d["det"], d["ide"], d["ev"], d["planes"]
    if det.empty and ev.empty:
        st.info("Aún no hay datos. Con el modelo de demostración, “Cargar la demostración completa”, en la barra lateral o en "
                "“Inicio”, carga historias clínicas inventadas y un historial inventado de 24 meses.")
        return
    hoy = pd.Timestamp(date.today())
    meses = st.radio("Periodo de los ERSP confirmados", [3, 6, 12, 24], index=2, horizontal=True,
                     format_func=lambda m: f"Últimos {m} meses", key="tb_meses")
    evp = _del_periodo(ev, hoy, meses)
    conf = ide[ide.estado == "confirmado"]
    noconf = ide[ide.estado == "no_confirmado"]
    pend = ide[ide.estado == "pendiente"]
    decididos = len(conf) + len(noconf)

    st.markdown("##### 1 · Identificar y validar")
    c = st.container(key="cifras_identificar").columns(6)
    c[0].metric("Historias clínicas analizadas", len(det))
    c[1].metric("Marcadas por el modelo", int(det.marca.sum()) if not det.empty else 0)
    c[2].metric("Eventos identificados", len(ide))
    c[3].metric("Pendientes de validar", len(pend))
    c[4].metric("Confirmados", len(conf))
    c[5].metric("Confirmación", f"{100 * len(conf) / decididos:.0f}\u00a0%" if decididos else "—",
                help="Confirmados entre los validados. En la demostración no mide el desempeño del modelo, porque las "
                     "historias salen de la misma plantilla de su entrenamiento.")

    verif = ciclo.verificar_planes(planes, ev, hoy) if not planes.empty else pd.DataFrame()
    pers, _ = ciclo.persistencia(ev, hoy)
    st.markdown("##### 2 · Priorizar, gestionar y verificar")
    c = st.container(key="cifras_gestionar").columns(6)
    c[0].metric(f"ERSP confirmados ({meses} meses)", len(evp))
    c[1].metric("Eventos distintos", evp.id_ev.nunique() if not evp.empty else 0)
    activos = planes[planes.estado != "gestionado"] if not planes.empty else planes
    vencidos = sum(ciclo.semaforo(p, hoy) == "Vencido" for p in activos.to_dict("records")) if not activos.empty else 0
    c[2].metric("Planes de acción en ejecución", len(activos), delta=f"{vencidos} {_plural(vencidos, 'vencido', 'vencidos')}" if vencidos else None,
                delta_color="inverse")
    c[3].metric("Grupos gestionados (num. 21.8)", int((planes.estado == "gestionado").sum()) if not planes.empty else 0)
    efect = int(verif.resultado.str.startswith("Efectivo").sum()) if not verif.empty else 0
    noef = int(verif.resultado.str.startswith("No efectivo").sum()) if not verif.empty else 0
    c[4].metric("Gestión efectiva / no efectiva", f"{efect} / {noef}",
                help="Efectiva: el evento no reapareció en el trimestre siguiente al cierre del plan.")
    c[5].metric("Eventos que persisten", int((pers.estado == "Persiste").sum()) if not pers.empty else 0,
                help="Aparecen en el último trimestre completo y también en el anterior, en el mismo servicio.")

    _matriz_en_tablero(ev, hoy)

    col1, col2 = st.columns([1, 1])
    with col1.container(border=True, height="stretch", key="panel_embudo"):
        st.markdown("**Embudo del ciclo**")
        embudo = pd.DataFrame({"etapa": ["1. Identificados", "2. Validados", "3. Confirmados", "4. Con plan de acción",
                                         "5. Gestionados", "6. Efectivos (no reaparecen)"],
                               "n": [len(ide), decididos, len(conf), len(planes), int((planes.estado == "gestionado").sum())
                                     if not planes.empty else 0, efect]})
        st.altair_chart(_legible(alt.Chart(embudo).mark_bar(color=ESMERALDA, cornerRadiusEnd=4, height=18).encode(
            x=alt.X("n:Q", title="Cantidad"), y=alt.Y("etapa:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=["etapa", "n"]).properties(height=230) + alt.Chart(embudo).mark_text(align="left", dx=3).encode(
            x="n:Q", y=alt.Y("etapa:N", sort=None), text="n:Q")), width="stretch")
        st.caption("Las etapas 1 a 3 cuentan los eventos identificados en las historias clínicas cargadas; las etapas 4 a 6, "
                   "los planes de acción registrados.")
    with col2.container(border=True, height="stretch", key="panel_meses"):
        st.markdown("**ERSP confirmados por mes**")
        if ev.empty:
            st.info("Aún no hay ERSP confirmados.")
        else:
            e2 = ev.assign(mes=pd.to_datetime(ev.fecha).dt.to_period("M").dt.to_timestamp(),
                           naturaleza=ev.id_ev.map(_nat).where(ev.id_ev.map(_nat).isin(NATURALEZAS), "Otras"))
            e2 = e2[e2.mes > (hoy - pd.DateOffset(months=24))]
            presentes = [n for n in NATURALEZAS if n in set(e2.naturaleza)] + (["Otras"] if "Otras" in set(e2.naturaleza) else [])
            colores = [SERIES[NATURALEZAS.index(n)] if n in NATURALEZAS else GRIS for n in presentes]
            st.altair_chart(_legible(alt.Chart(e2).mark_bar(stroke="white", strokeWidth=1).encode(
                x=alt.X("yearmonth(mes):T", title=None, axis=alt.Axis(format="%m/%Y", grid=False)),
                y=alt.Y("count():Q", title="ERSP", axis=alt.Axis(gridColor="#ececec")),
                color=alt.Color("naturaleza:N", title="Naturaleza", scale=alt.Scale(domain=presentes, range=colores),
                                legend=alt.Legend(orient="bottom", columns=2)),
                order=alt.Order("naturaleza:N"), tooltip=[alt.Tooltip("yearmonth(mes):T", title="Mes", format="%m/%Y"),
                                                          alt.Tooltip("naturaleza:N", title="Naturaleza"),
                                                          alt.Tooltip("count():Q", title="ERSP")]
            ).properties(height=260)), width="stretch")

    st.markdown("**Por Id. de Evento del Anexo N.° 02**")
    tabla = _tabla_por_evento(ide, evp, pers, planes, verif)
    if tabla.empty:
        st.info("Aún no hay eventos.")
    else:
        st.dataframe(tabla, hide_index=True, width="stretch", column_config={
            "Confirmación": st.column_config.ProgressColumn("Confirmación", format="percent", min_value=0, max_value=1)})
    col1, col2 = st.columns(2)
    with col1.container(border=True, height="stretch", key="panel_motivos"):
        st.markdown("**Motivos de no confirmación**")
        if noconf.empty:
            st.caption("Aún no hay eventos no confirmados.")
        else:
            m = noconf.motivo.value_counts().rename_axis("Motivo").reset_index(name="Eventos")
            st.dataframe(m, hide_index=True, width="stretch")
    with col2.container(border=True, height="stretch", key="panel_servicios"):
        st.markdown(f"**ERSP confirmados por servicio ({meses} meses)**")
        if evp.empty:
            st.caption("Sin ERSP en el periodo.")
        else:
            s = evp.servicio.str.upper().value_counts().rename_axis("servicio").reset_index(name="n")
            st.altair_chart(_legible(alt.Chart(s).mark_bar(color=ESMERALDA, cornerRadiusEnd=4, height=16).encode(
                x=alt.X("n:Q", title="ERSP"),
                y=alt.Y("servicio:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                tooltip=["servicio", "n"]
            ).properties(height=max(160, 60 + 26 * len(s)))), width="stretch")
    if not ev.empty:
        b = interoperabilidad.bundle_eventos(ev, _nombres())
        st.download_button("Exportar los ERSP confirmados en HL7 FHIR R4 (AdverseEvent)",
                           json.dumps(b, ensure_ascii=False, indent=1).encode("utf-8"), "ersp_confirmados_fhir.json",
                           "application/fhir+json", on_click="ignore")


def _tabla_por_evento(ide, evp, pers, planes, verif):
    ids = (set(ide.id_ev.dropna().astype(int)) | set(ide.id_ev_final.dropna().astype(int))) if not ide.empty else set()
    ids |= set(evp.id_ev.astype(int)) if not evp.empty else set()
    filas = []
    for i in sorted(ids):
        prop = ide[ide.id_ev == i]
        conf = int((ide.id_ev_final == i).sum())
        noconf = int((prop.estado == "no_confirmado").sum())
        decid = int((prop.estado != "pendiente").sum())
        p = pers[pers.id_ev == i] if not pers.empty else pers
        est = ", ".join(sorted(set(p.estado))) if not p.empty else "—"
        pl = planes[planes.id_ev == i] if not planes.empty else planes
        ver = verif[verif.id_ev == i].resultado.str.split(":").str[0].tolist() if not verif.empty else []
        filas.append({"Id. Evento": i, "Evento": catalogo.nombre(i), "Naturaleza": _nat(i),
                      "Identificados": len(prop), "Pendientes": int((prop.estado == "pendiente").sum()),
                      "Confirmados": conf, "No confirmados": noconf,
                      "Confirmación": (int(((prop.estado == "confirmado") & (prop.id_ev_final == i)).sum()) / decid) if decid else None,
                      "ERSP en el periodo": int((evp.id_ev == i).sum()) if not evp.empty else 0,
                      "Trimestres": est, "Planes": len(pl), "Verificación": "; ".join(ver) or "—"})
    sin_id = ide[ide.id_ev.isna() & ide.id_ev_final.isna()] if not ide.empty else ide
    if not sin_id.empty:                      # el modelo marcó la historia, pero no propuso un Id. de Evento
        filas.append({"Id. Evento": None, "Evento": "Por tipificar en “2 · Validar”", "Naturaleza": "—",
                      "Identificados": len(sin_id), "Pendientes": int((sin_id.estado == "pendiente").sum()),
                      "Confirmados": 0, "No confirmados": int((sin_id.estado == "no_confirmado").sum()),
                      "Confirmación": None, "ERSP en el periodo": 0, "Trimestres": "—", "Planes": 0, "Verificación": "—"})
    if not filas:
        return pd.DataFrame()
    t = pd.DataFrame(filas)
    t["Id. Evento"] = t["Id. Evento"].astype("Int64")
    return t.sort_values("ERSP en el periodo", ascending=False, kind="stable")


# ---------------------------------------------------------------- validar
def tab_validar(det_modelo, texto_de, detallado):
    st.html(diseno.encabezado(
        "Etapa 2 de 5", "Validar: confirmar o no confirmar cada evento identificado",
        "Cada evento que el sistema identificó en una historia clínica espera la decisión de una persona. Al "
        "confirmarlo, se indican el Id. de Evento del Anexo N.° 02 (num. 19.5), el proceso (num. 19.6), el servicio "
        "(num. 19.7) y la fecha, y el evento entra a la Matriz como ERSP confirmado. Al no confirmarlo, se indica el "
        "motivo. Ningún evento entra a la Matriz sin esta decisión."
        + (" Lo que se decide aquí puede servir además de ejemplo para una versión nueva del modelo (pestaña “Aprendizaje”)."
           if aprendizaje.disponible() else ""), "etapa_validar"))
    _aviso("validar")
    with almacen.conexion() as con:
        ide = almacen.identificados(con, practica=True)
    if ide.empty:
        st.info("Aún no hay eventos identificados. Se cargan historias clínicas en la pestaña “1 · Identificar” o con "
                "“Cargar la demostración completa”.")
    else:
        vista = st.radio("Mostrar", ["Pendientes", "Confirmados", "No confirmados", "Todos"], horizontal=True, key="va_vista")
        filtro = {"Pendientes": ["pendiente"], "Confirmados": ["confirmado"], "No confirmados": ["no_confirmado"],
                  "Todos": list(almacen.ESTADOS_IDENTIFICADO)}[vista]
        t = ide[ide.estado.isin(filtro)]
        de_practica = ide.origen == almacen.PRACTICA
        if de_practica.any() and not de_practica.all():
            cuales = st.radio("Historias", ["Todas", "De práctica", "Las demás"], horizontal=True, key="va_historias")
            if cuales != "Todas":
                t = t[de_practica[t.index] == (cuales == "De práctica")]
        st.dataframe(pd.DataFrame({
            "N.°": t.id, "Historia clínica": t.id_epicrisis, "Evento identificado": t.id_ev.map(_etq),
            "Fuente": t.fuente.map(almacen.FUENTES), "Prob. del evento": t.probabilidad,
            "Prob. de detección": t.prob_deteccion, "Estado": t.estado.map(almacen.ESTADOS_IDENTIFICADO),
            "Evento final": t.id_ev_final.map(lambda x: _etq(x) if pd.notna(x) else ""), "Motivo": t.motivo.fillna(""),
            "Validó": t.revisor.fillna("")}), hide_index=True, width="stretch", height=min(420, 38 + 35 * max(len(t), 1)),
            column_config={"Prob. del evento": st.column_config.NumberColumn(format="%.2f"),
                           "Prob. de detección": st.column_config.NumberColumn(format="%.2f")})
        if not t.empty:
            opciones = t.id.tolist()
            etiquetas = {r.id: f"N.° {r.id} · {r.id_epicrisis} · {_etq(r.id_ev)} · {almacen.ESTADOS_IDENTIFICADO[r.estado]}"
                         for r in t.itertuples()}
            sel = st.selectbox("Evento a validar", opciones, format_func=etiquetas.get, key="va_sel")
            _panel_validacion(ide.set_index("id").loc[sel], int(sel), texto_de)
    st.divider()
    if st.toggle("Registro detallado de eventos con el formulario del manual de anotación v2 (opcional)", key="va_detalle"):
        detallado()


def _panel_validacion(f, id_ide, texto_de):
    ep = texto_de(f.id_epicrisis)
    es_practica = f.origen == almacen.PRACTICA
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown(f"**Historia clínica {diseno.plano(f.id_epicrisis)}**")
        if ep:
            st.html(diseno.texto_clinico(ep["texto"], "hoja"))
            if ep.get("codigos_cie"):
                st.caption("Códigos CIE del alta: " + diseno.plano("; ".join(ep["codigos_cie"])))
    with col2:
        prob = f" · probabilidad {f.probabilidad:.2f}" if pd.notna(f.probabilidad) else ""
        if f.fuente == "muestra":
            st.markdown(f"**El modelo no marcó esta historia** (probabilidad de detección {f.prob_deteccion:.2f}). Se eligió al azar para "
                        "buscar eventos que se le escapan.")
        else:
            st.markdown(f"**Evento identificado:** {_etq(f.id_ev)}{prob}  \nFuente: {almacen.FUENTES.get(f.fuente, f.fuente)}")
        if es_practica:
            st.caption("Historia inventada de práctica: la decisión puede servir de ejemplo para el modelo y no entra a la Matriz.")
        if f.estado != "pendiente":
            txt = (f"Confirmado como {_etq(f.id_ev_final)} · {f.proceso} · {diseno.plano(f.servicio)} · {f.fecha_evento}"
                   if f.estado == "confirmado" else f"No confirmado: {f.motivo}")
            st.info(f"{txt}. Validó: {diseno.plano(f.revisor)} ({f.fecha_decision}).")
            if st.button("Volver a pendiente", key=f"va_reab_{id_ide}"):
                try:
                    with almacen.conexion() as con:
                        almacen.volver_a_pendiente(con, id_ide, _revisor())
                    _avisar("validar", "info", f"El evento N.° {id_ide} volvió a pendiente; si estaba confirmado, salió de la Matriz.")
                    st.rerun()
                except FALLAS as e:
                    st.error(str(e))
        ids = catalogo.eventos().index.tolist()
        defecto = int(f.id_ev_final) if pd.notna(f.id_ev_final) else (int(f.id_ev) if pd.notna(f.id_ev) else None)
        serv = str(((ep or {}).get("variables") or {}).get("servicio") or "")
        with st.form(f"va_conf_{id_ide}", enter_to_submit=False):       # la tecla Intro no confirma
            st.markdown("**Confirmar el evento**")
            id_ev = st.selectbox("Id. de Evento (Anexo N.° 02)", ids, index=ids.index(defecto) if defecto in ids else None,
                                 format_func=catalogo.etiqueta, placeholder="Elegir el evento")
            c1, c2 = st.columns(2)
            proceso = c1.selectbox("Proceso (num. 19.6)", catalogo.LISTA_PROCESOS,
                                   index=catalogo.LISTA_PROCESOS.index("Hospitalización"))
            servicio = c2.text_input("Servicio (num. 19.7)", value=serv)
            fecha = st.date_input("Fecha del evento", value=date.today(), format="DD/MM/YYYY")
            nota = st.text_input("Nota (opcional)")
            if st.form_submit_button("Confirmar", type="primary"):
                try:
                    with almacen.conexion() as con:
                        almacen.confirmar(con, id_ide, id_ev, proceso, servicio, fecha.isoformat(), _revisor(), nota)
                    _avisar("validar", "success", f"Evento N.° {id_ide} confirmado: {_etq(id_ev)}. "
                            + ("Puede servir de ejemplo para el aprendizaje." if es_practica else "Ya cuenta en la Matriz."))
                    st.rerun()
                except FALLAS as e:
                    st.error(str(e))
        with st.form(f"va_no_{id_ide}", enter_to_submit=False):
            st.markdown("**No confirmar el evento**")
            motivo = st.selectbox("Motivo (obligatorio)", MOTIVOS_NO, index=None, placeholder="Elegir el motivo")
            nota_no = st.text_input("Nota (obligatoria con “Otro”)")
            if st.form_submit_button("No confirmar"):
                try:
                    with almacen.conexion() as con:
                        almacen.no_confirmar(con, id_ide, motivo, _revisor(), nota_no)
                    _avisar("validar", "warning", f"Evento N.° {id_ide} no confirmado. Motivo: {motivo}."
                            + (" Si falta el evento correcto, se busca esta historia en “No confirmados” y se agrega ahí."
                               if motivo == revision.MOTIVO_OTRO_EVENTO else ""))
                    st.rerun()
                except FALLAS as e:
                    st.error(str(e))
        with st.expander("Agregar un evento que el sistema no identificó en esta historia"):
            nuevo = st.selectbox("Id. de Evento", ids, index=None, format_func=catalogo.etiqueta, key=f"va_add_ev_{id_ide}",
                                 placeholder="Elegir el evento")
            if st.button("Agregar a la lista de validación", key=f"va_add_{id_ide}", disabled=nuevo is None):
                try:
                    with almacen.conexion() as con:
                        n = almacen.agregar_identificado(con, f.id_epicrisis, nuevo, _revisor())
                    _avisar("validar", "success", f"Se agregó el evento N.° {n} ({_etq(nuevo)}) a la historia {diseno.plano(f.id_epicrisis)}.")
                    st.rerun()
                except FALLAS as e:
                    st.error(str(e))


# ---------------------------------------------------------------- gestionar
def tab_gestionar(matriz_actual):
    st.html(diseno.encabezado(
        "Etapa 4 de 5", "Gestionar: plan de acción de cada grupo priorizado (Anexo N.° 04)",
        "El comité del nivel de gestión elabora el plan dentro de los 10 días hábiles desde el periodo de corte "
        "(num. 21.3) y lo registra con actividades, responsables y plazos (num. 21.5). Plazo de ejecución: Nivel I, "
        "Servicio, hasta 2 meses; Nivel II, Departamento, hasta 3 meses; Nivel III, Dirección, hasta 4 meses "
        "(num. 21.6). Concluido el plazo, se verifica la ejecución, se adjunta el sustento y el grupo figura como "
        "“Gestionado” (num. 21.8). El plazo de ejecución se cuenta desde la fecha de registro del plan, porque el "
        "num. 21.6 no dice desde cuándo; los días hábiles no descuentan feriados.", "etapa_gestionar"))
    _aviso("gestionar")
    hoy = date.today()
    with almacen.conexion() as con:
        planes = almacen.planes(con)
        ev = almacen.eventos(con)
    if not planes.empty:
        verif = ciclo.verificar_planes(planes, ev, hoy)
        vista = pd.DataFrame({
            "N.°": verif.id, "Evento": verif.id_ev.map(_etq), "Proceso": verif.proceso, "Servicio": verif.servicio,
            "Nivel": verif.nivel, "Responsable": verif.responsable,
            "Plazo": [ciclo.semaforo(p, hoy) for p in verif.to_dict("records")],
            "Plan registrado": verif.fecha_plan, "Límite del plan (21.3)": verif.limite_plan,
            "Límite de ejecución (21.6)": verif.limite_ejecucion, "Actividades": verif.n_actividades,
            "Avance": verif.avance.fillna(0) / 100, "Verificación": verif.resultado})
        st.dataframe(vista.style.apply(lambda r: [f"background-color: {COLOR_SEMAFORO.get(r['Plazo'], '')}" if c == "Plazo" else
                                                  f"background-color: {_color_resultado(r['Verificación'])}" if c == "Verificación"
                                                  else "" for c in r.index], axis=1),
                     hide_index=True, width="stretch", column_config={
                         "Avance": st.column_config.ProgressColumn("Avance", format="percent", min_value=0, max_value=1)})
        sel = st.selectbox("Plan", planes.id.tolist(), format_func=lambda i: f"N.° {i} · {_etq(planes.set_index('id').loc[i, 'id_ev'])}"
                           f" · {planes.set_index('id').loc[i, 'servicio'] or planes.set_index('id').loc[i, 'proceso']}", key="pl_sel")
        _detalle_plan(planes.set_index("id").loc[sel], int(sel), hoy)
    else:
        st.info("Aún no hay planes de acción registrados.")
    st.divider()
    _nuevo_plan(matriz_actual, hoy)


def _color_resultado(txt):
    for k, c in COLOR_RESULTADO.items():
        if str(txt).startswith(k):
            return c
    return ""


def _detalle_plan(p, id_plan, hoy):
    with almacen.conexion() as con:
        act = almacen.actividades(con, id_plan)
    dato = {k: diseno.plano(p[k] or "—") for k in ("objetivo", "indicador", "basal", "meta", "comite", "responsable", "sustento")}
    st.markdown(f"**Plan N.° {id_plan} · {_etq(p.id_ev)}**  \nObjetivo: {dato['objetivo']} · Indicador: {dato['indicador']} · "
                f"Basal: {dato['basal']} · Meta: {dato['meta']}  \nComité: {dato['comite']} · Responsable: "
                f"{dato['responsable']} · Estado: {'Gestionado' if p.estado == 'gestionado' else 'En ejecución'}"
                + (f" · Cierre: {p.fecha_cierre}. Sustento: {dato['sustento']}" if p.estado == "gestionado" else ""))
    if act.empty:
        st.caption("El plan no tiene actividades.")
    else:
        t = act.rename(columns={"que": "Qué", "como": "Cómo", "quien": "Quién", "inicio": "Inicio", "fin": "Fin",
                                "donde": "Dónde", "porque": "Por qué", "costo": "Cuánto (S/)", "avance": "% completo"})
        editado = st.data_editor(t.drop(columns=["id_plan"]), key=f"pl_act_{id_plan}", hide_index=True, width="stretch",
                                 disabled=[c for c in t.columns if c not in ("% completo",)],
                                 column_config={"id": None, "% completo": st.column_config.NumberColumn(min_value=0, max_value=100, step=10)})
        if st.button("Guardar el avance", key=f"pl_av_{id_plan}"):
            try:
                with almacen.conexion() as con:
                    avance = pd.to_numeric(editado["% completo"], errors="coerce").fillna(0)   # celda vacía = 0
                    for (_, r), a in zip(editado.iterrows(), avance):
                        almacen.avance_actividad(con, int(r["id"]), int(a), _revisor())
                _avisar("gestionar", "success", "Avance guardado.")
                st.rerun()
            except FALLAS as e:
                st.error(str(e))
        st.download_button("Descargar el plan (Excel, formato del Anexo N.° 04)", _excel_plan(p, id_plan, act),
                           f"plan_accion_{id_plan}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore",
                           key=f"pl_xlsx_{id_plan}")
    with st.expander("Agregar una actividad"):
        with st.form(f"pl_nueva_act_{id_plan}"):
            c1, c2 = st.columns(2)
            que = c1.text_input("Qué")
            como = c2.text_input("Cómo")
            quien = c1.text_input("Quién")
            donde = c2.text_input("Dónde")
            porque = c1.text_input("Por qué")
            costo = c2.number_input("Cuánto (S/)", min_value=0.0, step=100.0)
            ini = c1.date_input("Inicio", value=hoy, format="DD/MM/YYYY")
            fin = c2.date_input("Fin", value=pd.Timestamp(p.limite_ejecucion).date(), format="DD/MM/YYYY")
            if st.form_submit_button("Agregar"):
                try:
                    with almacen.conexion() as con:
                        almacen.guardar_actividad(con, id_plan, {"que": que, "como": como, "quien": quien, "inicio": ini.isoformat(),
                                                                 "fin": fin.isoformat(), "donde": donde, "porque": porque,
                                                                 "costo": costo, "avance": 0})
                    _avisar("gestionar", "success", "Actividad agregada.")
                    st.rerun()
                except FALLAS as e:
                    st.error(str(e))
    if p.estado != "gestionado":
        with st.form(f"pl_cerrar_{id_plan}"):
            st.markdown("**Dar por concluida la gestión (num. 21.8)**")
            fc = st.date_input("Fecha de verificación", value=hoy, format="DD/MM/YYYY")
            sustento = st.text_area("Sustento de la verificación de la ejecución (obligatorio)", height=80)
            if st.form_submit_button("Registrar como gestionado"):
                try:
                    with almacen.conexion() as con:
                        almacen.cerrar_plan(con, id_plan, fc.isoformat(), sustento, _revisor())
                    _avisar("gestionar", "success", f"El plan N.° {id_plan} figura como gestionado. La verificación del resultado empieza: "
                                       "si el evento reaparece en los 3 meses siguientes, la gestión no fue efectiva.")
                    st.rerun()
                except FALLAS as e:
                    st.error(str(e))
    elif st.button("Reabrir el plan", key=f"pl_reab_{id_plan}"):
        try:
            with almacen.conexion() as con:
                almacen.reabrir_plan(con, id_plan, _revisor())
            st.rerun()
        except FALLAS as e:
            st.error(str(e))


def _excel_plan(p, id_plan, act):
    cab = pd.DataFrame({"Campo": ["PLAN DE ACCIÓN DE LOS EVENTOS RELACIONADOS CON LA SEGURIDAD DEL PACIENTE (Anexo N.° 04)",
                                  "Evento", "Proceso", "Servicio", "Nivel de gestión", "Comité", "Responsable",
                                  "Fecha de creación", "Objetivo", "Indicador", "Basal", "Meta", "Límite de ejecución"],
                        "Valor": ["", _etq(p.id_ev), p.proceso, p.servicio, p.nivel, p.comite, p.responsable, p.fecha_plan,
                                  p.objetivo, p.indicador, p.basal, p.meta, p.limite_ejecucion]})
    det = act.rename(columns={"que": "QUÉ", "como": "CÓMO", "quien": "QUIÉN", "inicio": "CUÁNDO: inicio", "fin": "CUÁNDO: fin",
                              "donde": "DÓNDE", "porque": "POR QUÉ", "costo": "CUÁNTO (COSTO)", "avance": "% COMPLETO"})
    det = det[["QUÉ", "CÓMO", "QUIÉN", "CUÁNDO: inicio", "CUÁNDO: fin", "DÓNDE", "POR QUÉ", "CUÁNTO (COSTO)", "% COMPLETO"]]
    cab, det = _sin_formulas(cab), _sin_formulas(det)
    b = io.BytesIO()
    with pd.ExcelWriter(b) as w:
        cab.to_excel(w, index=False, sheet_name="Plan de acción")
        det.to_excel(w, index=False, sheet_name="Plan de acción", startrow=len(cab) + 2)
    return b.getvalue()


def _sin_formulas(t):
    """Un texto escrito por un usuario que empieza con =, +, - o @ se guarda como texto y no como fórmula de Excel."""
    def f(v):
        return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v
    return t.map(f)


def _nuevo_plan(m, hoy):
    st.markdown("**Registrar un plan de acción**")
    if m is None or m.tabla.empty:
        st.caption("Los grupos salen de la Matriz de la pestaña “3 · Priorizar”, con su fecha de corte y su nivel. Aún no hay "
                   "grupos priorizados en el periodo de corte vigente.")
        return
    t = m.tabla.dropna(subset=["nivel"]).reset_index(drop=True)
    if t.empty:
        st.caption("La Matriz no tiene grupos con nivel de gestión.")
        return
    fecha_corte = m.periodo[1].date()
    opciones = list(range(len(t)))
    i = st.selectbox("Grupo priorizado (Matriz del corte del " + f"{fecha_corte:%d/%m/%Y})", opciones,
                     format_func=lambda k: f"{_etq(t.loc[k, 'id_ev'])} · {t.loc[k, 'proceso']} · Nivel {t.loc[k, 'nivel']} "
                                           f"({t.loc[k, 'responsable']})", key="pl_grupo")
    g = t.loc[i]
    limite_plan = ciclo.limite_plan(fecha_corte)
    st.caption(f"Plan hasta el {limite_plan:%d/%m/%Y} (10 días hábiles desde el corte, num. 21.3) · ejecución hasta "
               f"{ciclo.MESES_EJECUCION[g.nivel]} meses ({ciclo.INSTANCIA[g.nivel]}, num. 21.6).")
    with st.form("pl_nuevo"):
        c1, c2 = st.columns(2)
        servicio = c1.text_input("Servicio", value="")
        objetivo = c2.text_input("Objetivo")
        indicador = c1.text_input("Indicador", value="ERSP confirmados por trimestre")
        basal = c2.text_input("Basal")
        meta = c1.text_input("Meta", value="Cero ERSP en el trimestre siguiente al cierre")
        st.markdown("Actividades (5W2H)")
        acts = st.data_editor(pd.DataFrame({"Qué": [""], "Cómo": [""], "Quién": [""], "Dónde": [""], "Por qué": [""],
                                            "Cuánto (S/)": [0.0], "Fin": [ciclo.limite_ejecucion(hoy, g.nivel)]}),
                              num_rows="dynamic", key="pl_acts", width="stretch",
                              column_config={"Fin": st.column_config.DateColumn("Fin", format="DD/MM/YYYY")})
        if st.form_submit_button("Registrar el plan", type="primary"):
            filas = [r for r in acts.to_dict("records") if str(r.get("Qué") or "").strip()]
            try:
                actividades = [{"que": r["Qué"], "como": r["Cómo"], "quien": r["Quién"], "inicio": hoy.isoformat(),
                                "fin": pd.Timestamp(r["Fin"]).date().isoformat() if pd.notna(r["Fin"]) else None,
                                "donde": r["Dónde"], "porque": r["Por qué"], "costo": r["Cuánto (S/)"], "avance": 0}
                               for r in filas]
                if not actividades:
                    raise ValueError("El plan lleva al menos una actividad con qué, quién y fin.")
                with almacen.conexion() as con:
                    n = almacen.guardar_plan(con, {
                        "id_ev": int(g.id_ev), "proceso": g.proceso, "servicio": servicio.strip() or None, "nivel": g.nivel,
                        "responsable": g.responsable, "comite": g.comite, "fecha_corte": fecha_corte.isoformat(),
                        "fecha_plan": hoy.isoformat(), "limite_plan": limite_plan.isoformat(),
                        "limite_ejecucion": ciclo.limite_ejecucion(hoy, g.nivel).isoformat(), "objetivo": objetivo,
                        "indicador": indicador, "basal": basal, "meta": meta, "revisor": _revisor(), "origen": "usuario"},
                        actividades)
                _avisar("gestionar", "success", f"Plan N.° {n} registrado.")
                st.rerun()
            except FALLAS as e:
                st.error(str(e))


# ---------------------------------------------------------------- verificar y proyectar
def tab_verificar():
    st.html(diseno.encabezado(
        "Etapa 5 de 5", "Verificar y proyectar: ¿el evento sigue apareciendo?",
        "Regla de verificación del sistema: si un evento con el mismo Id. de Evento vuelve a aparecer en el mismo "
        "servicio en el trimestre siguiente, la gestión no fue efectiva. La Directiva pide verificar la ejecución "
        "de las acciones (num. 21.8); esta regla verifica además el resultado.", "etapa_verificar"))
    hoy = date.today()
    with almacen.conexion() as con:
        ev = almacen.eventos(con)
        planes = almacen.planes(con)
    if ev.empty:
        st.info("Aún no hay ERSP confirmados.")
        return
    agrupar = st.radio("Agrupar por", ["Id. de Evento y servicio", "Id. de Evento y proceso", "Id. de Evento"], horizontal=True,
                       key="vf_agrupar")
    claves = {"Id. de Evento y servicio": ("id_ev", "servicio"), "Id. de Evento y proceso": ("id_ev", "proceso"),
              "Id. de Evento": ("id_ev",)}[agrupar]
    ev2 = ev.assign(servicio=ev.servicio.str.upper())
    t, trimestres = ciclo.persistencia(ev2, hoy, claves)
    st.markdown(f"**1 · ERSP confirmados por trimestre** (último trimestre completo: {trimestres[-1].year} T{trimestres[-1].quarter}; "
                "el trimestre en curso se muestra aparte y no decide el estado)")
    if not t.empty:
        t.insert(1, "evento", t.id_ev.map(catalogo.nombre))
        cols = {str(q): f"{q.year} T{q.quarter}" for q in trimestres}
        vista = t.rename(columns=cols | {"id_ev": "Id. Evento", "evento": "Evento", "servicio": "Servicio", "proceso": "Proceso",
                                         "en_curso": "En curso", "racha": "Trimestres seguidos", "estado": "Estado"})
        st.dataframe(vista.style.apply(lambda r: [f"background-color: {COLOR_ESTADO.get(r['Estado'], '')}"
                                                  if c == "Estado" else "" for c in r.index], axis=1),
                     hide_index=True, width="stretch")
        n = t.estado.value_counts()
        st.caption(f"Persisten {n.get('Persiste', 0)} grupos, aparecieron {n.get('Apareció', 0)}, no reaparecieron "
                   f"{n.get('No reapareció', 0)}.")
    st.markdown("**2 · Verificación de los planes de acción**")
    if planes.empty:
        st.caption("Aún no hay planes de acción.")
    else:
        v = ciclo.verificar_planes(planes, ev, hoy)
        vista = pd.DataFrame({"N.°": v.id, "Evento": v.id_ev.map(_etq), "Proceso": v.proceso, "Servicio": v.servicio,
                              "Estado": v.estado.map({"gestionado": "Gestionado", "en_ejecucion": "En ejecución"}),
                              "ERSP en los 3 meses previos al plan": v.antes, "Ventana de verificación": v.ventana,
                              "ERSP en la ventana": v.despues, "Resultado": v.resultado})
        st.dataframe(vista.style.apply(lambda r: [f"background-color: {_color_resultado(r['Resultado'])}"
                                                  if c == "Resultado" else "" for c in r.index], axis=1),
                     hide_index=True, width="stretch")
    st.markdown("**3 · Tendencia y proyección a 3, 6 y 12 meses si no se hace nada**")
    ids = sorted(ev.id_ev.astype(int).unique())
    sel = st.selectbox("Evento", ["Todos los ERSP"] + ids, format_func=lambda x: x if isinstance(x, str) else _etq(x),
                       key="vf_evento")
    meses = st.slider("Meses de historia para la tendencia", 12, 36, 24, step=6, key="vf_meses")
    serie = ciclo.serie_mensual(ev, hoy, meses, id_ev=None if isinstance(sel, str) else sel)
    r = ciclo.proyectar(serie)
    if not r["suficiente"]:
        st.warning(f"{r['motivo']} La serie tiene {r['meses']} meses y {r['eventos']} ERSP.")
    else:
        _grafico_proyeccion(r)
        c = st.container(key="cifras_tendencia").columns(4)
        c[0].metric("Tendencia", r["tendencia"],
                    help="En aumento o en descenso si el intervalo de confianza del 95 % del cambio anual no incluye el cero.")
        c[1].metric("Cambio anual estimado", f"{100 * r['cambio_anual']:+.0f}\u00a0%",
                    help=f"Intervalo de confianza del 95 %: de {100 * r['cambio_anual_li']:+.0f} % a {100 * r['cambio_anual_ls']:+.0f} %. "
                         f"p = {r['p']:.3f}")
        c[2].metric("Promedio mensual observado", f"{r['promedio_mensual']:.1f}")
        c[3].metric("Últimos 12 meses completos", r["ultimos12"] if r["ultimos12"] is not None else "—",
                    help="Sin el mes en curso. Por eso puede ser distinto de los ERSP de 12 meses de Inicio y del Tablero, que "
                         "cuentan hasta hoy.")
        pr = pd.DataFrame(r["proyecciones"])
        pr_vista = pd.DataFrame({"Horizonte": pr.horizonte.map(lambda h: f"Próximos {h} meses"),
                                 "ERSP esperados": pr.esperado.round(1),
                                 "Intervalo del 95 %": [f"{a:.0f} a {b:.0f}" for a, b in zip(pr.li, pr.ls)],
                                 "ERSP por mes al final del horizonte": pr.mensual_al_final.round(1)})
        st.dataframe(pr_vista, hide_index=True, width="stretch")
        if r["ultimos12"]:
            p12 = r["proyecciones"][-1]["esperado"]
            st.write(f"Si no se hace nada, en los próximos 12 meses se esperan {p12:.0f} ERSP (intervalo del 95 %: "
                     f"{r['proyecciones'][-1]['li']:.0f} a {r['proyecciones'][-1]['ls']:.0f}), frente a {r['ultimos12']} de "
                     f"los últimos 12 meses completos, sin el mes en curso.")
        st.caption("Método: regresión de Poisson de los ERSP por mes sobre el tiempo, con la sobredispersión estimada "
                   f"(φ = {r['phi']:.2f}), e intervalos por simulación que incluyen la incertidumbre de la tendencia. Supone "
                   "que la tendencia de la serie continúa igual y no incluye el efecto de planes futuros. Con pocos ERSP por "
                   "mes, los intervalos son amplios.")
    with st.expander("Tendencia y proyección por Id. de Evento"):
        pe = ciclo.proyectar_por_evento(ev, hoy, meses)
        if not pe.empty:
            pe.insert(1, "evento", pe.id_ev.map(catalogo.nombre))
            st.dataframe(pe.rename(columns={"id_ev": "Id. Evento", "evento": "Evento", "meses": "Meses", "eventos": "ERSP",
                                            "tendencia": "Tendencia", "cambio_anual": "Cambio anual", "p": "p",
                                            "ultimos12": "Últimos 12 meses completos", "p3": "Proyección 3 meses",
                                            "p6": "Proyección 6 meses", "p12": "Proyección 12 meses"}),
                         hide_index=True, width="stretch", column_order=["Id. Evento", "Evento", "ERSP", "Tendencia",
                                                                         "Cambio anual", "p", "Últimos 12 meses completos",
                                                                         "Proyección 3 meses", "Proyección 6 meses",
                                                                         "Proyección 12 meses"],
                         column_config={"Cambio anual": st.column_config.NumberColumn(format="percent"),
                                        "p": st.column_config.NumberColumn(format="%.3f"),
                                        "Proyección 3 meses": st.column_config.NumberColumn(format="%.1f"),
                                        "Proyección 6 meses": st.column_config.NumberColumn(format="%.1f"),
                                        "Proyección 12 meses": st.column_config.NumberColumn(format="%.1f")})


def _grafico_proyeccion(r):
    obs = r["ajuste"].assign(fecha=lambda d: pd.PeriodIndex(d.mes, freq="M").to_timestamp())
    fut = r["mensual"].assign(fecha=lambda d: pd.PeriodIndex(d.mes, freq="M").to_timestamp())
    base = alt.Chart(obs).encode(x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%m/%Y")))
    barras = base.mark_bar(color=ESMERALDA_CLARO, cornerRadiusEnd=3).encode(y=alt.Y("observado:Q", title="ERSP por mes"),
                                                                tooltip=[alt.Tooltip("fecha:T", format="%m/%Y"), "observado"])
    ajuste = base.mark_line(color=MARINO, strokeWidth=2).encode(y="ajustado:Q")
    banda = alt.Chart(fut).mark_area(color=ORO, opacity=0.18).encode(x="fecha:T", y="li:Q", y2="ls:Q")
    linea = alt.Chart(fut).mark_line(color=ORO, strokeWidth=2, strokeDash=[6, 4]).encode(
        x="fecha:T", y="esperado:Q", tooltip=[alt.Tooltip("fecha:T", format="%m/%Y"), alt.Tooltip("esperado:Q", format=".1f"),
                                               alt.Tooltip("li:Q", format=".0f"), alt.Tooltip("ls:Q", format=".0f")])
    st.container(border=True, key="panel_proyeccion").altair_chart(
        _legible((barras + ajuste + banda + linea).properties(height=300)), width="stretch")
    st.caption("Barras verde claro: ERSP confirmados por mes. Línea azul marino: tendencia ajustada. Línea dorada discontinua y banda: "
               "proyección sin intervención con su intervalo del 95 % por mes.")
