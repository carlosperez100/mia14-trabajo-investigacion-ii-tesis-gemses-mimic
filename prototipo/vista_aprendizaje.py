# -*- coding: utf-8 -*-
"""
PANTALLA “APRENDIZAJE” (Streamlit): reunir decisiones, entrenar una versión candidata, compararla con la que está en uso y
decidir. La llama prototipo/app.py; el cálculo y las reglas están en aprendizaje.py, y el aspecto, en diseno.py.
"""
import hashlib
import json
import re

import altair as alt
import pandas as pd
import streamlit as st

from . import almacen, aprendizaje as ap, diseno, practica
from .contrato import CORTE
from .detector import ErrorModelo
from .rutas import ruta_modelo_demo
from .vistas_ciclo import SERIES, TINTE, _legible, _plural, _revisor

NB = "\u00a0"                    # espacio que no se parte, entre la cifra y su unidad
FALLAS = (ap.ErrorAprendizaje, ErrorModelo, almacen.BaseOcupada)      # se muestran con su mensaje
FLOTANTE = 104                   # un aviso flotante más largo se corta y muestra un botón en inglés
CORTO = {"sensibilidad": "Sensibilidad", "vpp": "Valor predictivo positivo", "previas": "Marcadas por error", "otras": "Otras palabras"}
COLOR_LECTURA = {"mejora": TINTE["bien"], "empeora": TINTE["grave"], "sin diferencia clara": TINTE["neutro"]}


def _avisar(tipo, texto):
    st.session_state["aviso_aprende"] = (tipo, texto)


def _corto(texto):
    """Las primeras oraciones que caben en un aviso flotante. El texto completo queda arriba de la pestaña."""
    corto, *resto = re.split(r"(?<=\.) (?=[A-ZÁÉÍÓÚÑ“])", texto)
    for oracion in resto:
        if len(corto) + 1 + len(oracion) > FLOTANTE:
            break
        corto += " " + oracion
    return corto if len(corto) <= FLOTANTE else corto[:FLOTANTE - 1].rsplit(" ", 1)[0] + "…"


def _aviso():
    a = st.session_state.pop("aviso_aprende", None)
    if a:
        getattr(st, a[0])(a[1])
        st.toast(_corto(a[1]))       # el botón que se pulsó puede estar más abajo, donde el aviso de arriba no se ve


def _pct(x, signo=False):
    return "sin dato" if pd.isna(x) else f"{100 * x:{'+' if signo else ''}.1f}{NB}%"


def _puntos(x):
    """Diferencia en puntos porcentuales, con el signo menos tipográfico."""
    p = round(100 * x, 1)
    return f"{p:+.1f}".replace("-", "−") if p else "0.0"


def nombre_version(v, frase=False):
    """“Versión 2” o, dentro de una frase, “la versión 2”. La versión 0 es el modelo inicial."""
    if int(v) == ap.INICIAL:
        return "el modelo inicial" if frase else "Modelo inicial"
    return f"la versión {int(v)}" if frase else f"Versión {int(v)}"


def _hacer(accion, *args, exito=None, **kw):
    """Ejecuta una acción sobre las versiones. Si no se puede hacer, se muestra por qué."""
    st.session_state.pop("ap_vista", None)
    try:
        with almacen.conexion() as con:
            accion(con, *args, **kw)
        _avisar("success", exito)
        return True
    except FALLAS as e:
        _avisar("error", str(e))
        return False


def _identidad(fila):
    """Número e identidad de una versión. El número solo no basta: al empezar de nuevo, vuelve a contar desde la 1."""
    return (int(fila["version"]), ap.identidad(fila)) if fila else (ap.INICIAL, None)


def _cambio_en_otra_pagina(vigente, candidata):
    """Dice si otra página decidió la candidata que se miraba o cambió la versión en uso. Lo que se pulsó aquí no tiene efecto,
    porque los botones llevan el número y la identidad de su versión: nadie aprueba una que no vio."""
    ahora = _identidad(vigente), _identidad(candidata)
    antes = st.session_state.get("ap_vista") or ahora
    st.session_state["ap_vista"] = ahora
    if antes[1][0] != ap.INICIAL and antes[1] != ahora[1]:
        st.info(f"{nombre_version(antes[1][0])} ya se decidió o se borró desde otra página. Lo que se haya pulsado aquí sobre ella no tuvo "
                "efecto.")
    elif antes[0] != ahora[0]:
        st.info(f"La versión en uso cambió desde otra página. Ahora está en uso {nombre_version(ahora[0][0], frase=True)}.")


def _declaradas(cargadas, proxima):
    """(clave de la casilla, huellas que se declararon inventadas, si el grupo cambió desde entonces). La declaración vale para
    las historias que se estaban mirando y para la próxima versión: si se cargan otras o se entrena otra, se vuelve a marcar."""
    grupo = hashlib.sha256("".join(sorted(cargadas.huella)).encode()).hexdigest()[:12]
    clave = f"ap_usuarios_{proxima}_{grupo}"
    marcada = bool(len(cargadas)) and bool(st.session_state.get(clave))
    antes = st.session_state.get("ap_declarado")
    st.session_state["ap_declarado"] = grupo if marcada else None
    return clave, tuple(cargadas.huella) if marcada else (), antes not in (None, grupo)


# ---------------------------------------------------------------- pantalla
def tab_aprendizaje(det, error=None):
    st.html(diseno.encabezado(
        "Mejora continua", "Aprendizaje: el modelo aprende de lo que las personas deciden",
        "Lo que se decide en “2 · Validar” puede servir de ejemplo. Con las historias decididas se entrena una versión "
        "candidata y se compara con la que está en uso. Una persona la aprueba o la rechaza. El modelo no cambia solo, y se "
        "puede volver a una versión que ya estuvo en uso. Es una demostración con historias inventadas: la tesis no evaluó "
        "este aprendizaje."))
    _aviso()
    if not ap.disponible():
        st.info("El aprendizaje solo funciona con el modelo de demostración. El modelo de la tesis no cambia por esta vía.")
        return
    with almacen.conexion() as con:
        vigente, candidata, versiones = ap.en_uso(con), ap.candidata(con), ap.versiones(con)
        d = ap.decisiones(con)
        cargadas = ap.de_usuarios(d)
        casilla, declaradas, cambiaron = _declaradas(cargadas, len(versiones) + 1)
        e = ap.ejemplos(con, declaradas, d)
        tanda = ap.siguiente_tanda(con)
        pendientes = con.execute("""SELECT COUNT(*) FROM identificados JOIN epicrisis USING (id_epicrisis)
                                    WHERE origen = ? AND estado = 'pendiente'""", (almacen.PRACTICA,)).fetchone()[0]
        desfase = ap.desactualizadas(con, candidata["version"], d) if candidata else 0
        historial = ap.decisiones_de_versiones(con)
        seguimiento = ap.seguimiento(con, _huella_inicial(), d)
    if det is None:
        st.error(f"{nombre_version(vigente['version']) if vigente else 'El modelo'} no se puede abrir. {error or ''}")
        if vigente:
            _volver(versiones, vigente)
        return
    _cambio_en_otra_pagina(vigente, candidata)
    if cambiaron:
        st.info("Cambiaron las historias cargadas por usuarios. Para incluirlas, se vuelve a marcar la casilla.")
    nuevas = int(e.nueva.sum())
    comparacion = _fila(versiones, candidata["version"]).comparacion if candidata else None
    # la comparación deja de servir si la versión en uso cambió después de entrenar la candidata
    sirve = not candidata or int(candidata["origen"]) == (int(vigente["version"]) if vigente else ap.INICIAL)
    st.html(diseno.pasos(_recorrido(nuevas, candidata, comparacion, sirve)))
    _reunir(d, e, nuevas, cargadas, casilla, tanda, pendientes)
    _comparar(nuevas, vigente, candidata, comparacion, sirve, desfase, declaradas, cambiaron)
    if len(versiones):
        _versiones(versiones, vigente, historial, seguimiento)
    _reglas()


def _huella_inicial():
    """Huella del modelo inicial, según su ficha: sirve para saber qué versión procesó cada historia. Si la ficha falta o está
    dañada, el seguimiento no cuenta las del modelo inicial y lo demás sigue."""
    try:
        return str(json.loads(ruta_modelo_demo().with_suffix(".ficha.json").read_text(encoding="utf-8"))["sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _fila(versiones, version):
    return versiones[versiones.version == int(version)].iloc[0]


def _recorrido(nuevas, candidata, comparacion, sirve):
    if candidata and not sirve:
        return [("Reunir decisiones", f"{candidata['n_nuevas']} historias nuevas en esta tanda.", "hecho"),
                ("Entrenar una candidata", f"{nombre_version(candidata['version'])} entrenada.", "hecho"),
                ("Comparar", "La versión en uso cambió: la comparación ya no sirve.", "falta"),
                ("Decidir", "Se rechaza y se entrena otra.", "ahora")]
    if candidata:
        lecturas = [m["lectura"] for m in (*comparacion["medidas"].values(), comparacion.get("evento")) if m]
        n = {k: lecturas.count(k) for k in COLOR_LECTURA}
        resumen = [f"{n['mejora']} {_plural(n['mejora'], 'medida mejora', 'medidas mejoran')}"] if n["mejora"] else []
        resumen += [f"{n['empeora']} {_plural(n['empeora'], 'empeora', 'empeoran')}"] if n["empeora"] else []
        resumen += [f"{n['sin diferencia clara']} sin diferencia clara"] if n["sin diferencia clara"] else []
        return [("Reunir decisiones", f"{candidata['n_nuevas']} historias nuevas en esta tanda.", "hecho"),
                ("Entrenar una candidata", f"{nombre_version(candidata['version'])} entrenada.", "hecho"),
                ("Comparar", "; ".join(resumen).capitalize() + ".", "hecho"),
                ("Decidir", "Una persona la aprueba o la rechaza.", "ahora")]
    lista = nuevas >= ap.MIN_NUEVAS
    faltan = ap.MIN_NUEVAS - nuevas
    return [("Reunir decisiones", f"{nuevas} {_plural(nuevas, 'historia nueva', 'historias nuevas')}. "
             + ("Alcanza para entrenar." if lista else f"{_plural(faltan, 'Falta', 'Faltan')} {faltan} para el mínimo de {ap.MIN_NUEVAS}."),
             "hecho" if lista else "ahora"),
            ("Entrenar una candidata", "Con las 600 historias iniciales y todas las decididas.", "ahora" if lista else "falta"),
            ("Comparar", f"En {practica.N_COMPARACION} historias reservadas que el modelo no usa para aprender.", "falta"),
            ("Decidir", "Una persona la aprueba o la rechaza.", "falta")]


# ---------------------------------------------------------------- 1. reunir decisiones
def _cargar_practica():
    try:
        r = ap.cargar_practica()
    except FALLAS as err:
        _avisar("error", str(err))
        return
    _avisar("success", f"Tanda {r['tanda']} de práctica: {r['historias']} historias inventadas. El modelo en uso marcó {r['marcadas']}. A "
                       f"“2 · Validar” pasaron esas y {r['muestra']} no marcadas, elegidas al azar.")


def _simular():
    try:
        n = ap.simular_decisiones()
    except FALLAS as err:
        _avisar("error", str(err))
        return
    _avisar("info", f"Se simularon {n} decisiones con la respuesta que ya traen las historias inventadas. No las tomó una persona.")


def _reunir(d, e, nuevas, cargadas, casilla, tanda, pendientes):
    st.html(diseno.seccion("Decisiones reunidas", "Una historia clínica enseña cuando todos sus eventos están decididos y se sabe si "
                                                  "hubo uno. Las de práctica no cuentan en Inicio, en el Tablero ni en la Matriz."))
    izq, der = st.columns([1.25, 1], gap="large")
    with izq:
        with st.container(key="cifras_aprende"):
            c = st.columns(3)
            c[0].metric("Historias que enseñan", len(e))
            c[1].metric("De ellas, nuevas", nuevas, help="El modelo en uso todavía no aprendió de ellas.")
            c[2].metric("Con decisión simulada", int(e.simulada.sum()), help="Las decidió la simulación, no una persona.")
        if len(e):
            st.caption(f"Enseñan que hay evento: {int(e.y.sum())}. Enseñan que no lo hay: {int((e.y == 0).sum())}.")
        fuera = d[d.excluida != ""].excluida.value_counts()
        if len(fuera):
            st.caption("No sirven de ejemplo: " + "; ".join(f"{n} ({k[0].lower() + k[1:]})" for k, n in fuera.items()) + ".")
        if len(cargadas):
            st.checkbox(f"Incluir {len(cargadas)} {_plural(len(cargadas), 'historia cargada', 'historias cargadas')} por usuarios. Se declara "
                        "que son inventadas y que no tienen datos de pacientes.", key=casilla,
                        help="El sistema no puede comprobarlo. Vale para una sola versión y para estas historias: si se cargan otras, se "
                             "vuelve a marcar.")
    with der:
        st.markdown("**Historias de práctica**")
        st.caption("Son inventadas y traen dos dificultades: daños que el paciente ya tenía al ingreso y eventos escritos con otras "
                   "palabras.")
        if pendientes:
            st.html(diseno.botones([(f"Validar {pendientes} {_plural(pendientes, 'pendiente', 'pendientes')}", "2 · Validar")]))
            st.button(f"Simular {_plural(pendientes, 'la decisión pendiente', f'las {pendientes} decisiones pendientes')}", key="ap_simular",
                      on_click=_simular, width="stretch",
                      help="Para mostrar el recorrido completo. Usa la respuesta que traen las historias inventadas, la guarda a "
                           "nombre de “Simulación” y no toca lo que ya decidió una persona.")
        st.button(f"Cargar la tanda {tanda} ({practica.N_TANDA} historias)", key="ap_cargar", on_click=_cargar_practica,
                  type="primary" if not pendientes and nuevas < ap.MIN_NUEVAS else "secondary", width="stretch",
                  help="El modelo en uso las procesa. Pasan a “2 · Validar” las marcadas y una muestra al azar de las no marcadas; "
                       "sin esa muestra, el modelo solo aprendería de lo que él mismo marcó.")


# ---------------------------------------------------------------- 2 y 3. candidata, comparación y decisión
def _detalle(clave, m):
    casos = {"sensibilidad": "historias con evento", "vpp": "historias marcadas", "previas": "historias sin evento, con daño previo",
             "otras": "historias con estos eventos"}[clave]
    n = str(m["n_actual"]) if m["n_actual"] == m["n_nueva"] else f"{m['n_actual']} y {m['n_nueva']}"
    return (("" if ap.MEDIDAS[clave][1] else "Mejor si baja. ") + f"Diferencia: {_puntos(m['nueva'] - m['actual'])} puntos. Intervalo de "
            f"confianza del 95{NB}%: de {_puntos(m['li'])} a {_puntos(m['ls'])}. Sobre {n} {casos}.")


def _comparar(nuevas, vigente, candidata, comparacion, sirve, desfase, declaradas, cambiaron):
    en_uso = nombre_version(vigente["version"] if vigente else ap.INICIAL, frase=True)
    if not candidata:
        st.html(diseno.seccion("Versión candidata", f"En uso: {en_uso}. La candidata se entrena desde cero y solo entra en uso si una "
                                                    "persona la aprueba."))
        faltan = ap.MIN_NUEVAS - nuevas
        if st.button("Entrenar la versión candidata", key="ap_entrenar", type="primary" if faltan <= 0 else "secondary",
                     disabled=faltan > 0, help=f"Se necesitan {ap.MIN_NUEVAS} historias decididas nuevas o más. Tarda unos "
                                               "segundos.") and not cambiaron:
            with st.spinner("Entrenando la candidata y comparándola con la versión en uso…"):
                try:
                    v = ap.entrenar_candidata(_revisor(), declaradas)
                    _avisar("success", f"{nombre_version(v)} entrenada. Espera la decisión de una persona.")
                except FALLAS as err:
                    _avisar("error", str(err))
            st.rerun()
        if faltan > 0:
            st.caption(f"{_plural(faltan, 'Falta 1 historia decidida nueva', f'Faltan {faltan} historias decididas nuevas')} para poder "
                       "entrenarla.")
        return
    v = int(candidata["version"])
    if not sirve:
        st.html(diseno.seccion(nombre_version(v), "Espera una decisión."))
        st.warning(f"Se comparó con {nombre_version(candidata['origen'], frase=True)}, pero ahora está en uso {en_uso}. La comparación ya no "
                   "sirve para aprobarla. Se rechaza y se entrena otra: las decisiones siguen disponibles.")
        _decidir(candidata, comparacion, sirve)
        return
    st.html(diseno.seccion(f"{nombre_version(v)} frente {'a ' + en_uso if vigente else 'al modelo inicial'}",
                           f"Aprendió de {candidata['n_decisiones']} historias decididas: {candidata['n_nuevas']} son nuevas y "
                           f"{candidata['n_simuladas']} tienen decisión simulada. Las dos versiones se miden en las mismas "
                           f"{comparacion['n']} historias inventadas, {comparacion['con_evento']} con evento, que ninguna usó para aprender."))
    st.html(diseno.medidas([(ap.MEDIDAS[k][0], _pct(m["actual"]), _pct(m["nueva"]), m["lectura"], _detalle(k, m))
                            for k, m in comparacion["medidas"].items()]))
    m = comparacion.get("evento")
    if m:
        st.markdown(f"**Id. de Evento.** En las {m['n_actual']} historias reservadas con evento, el primer Id. propuesto es correcto en "
                    f"{m['cumplen_actual']} con {en_uso} y en {m['cumplen_nueva']} con la candidata: {m['lectura']}.")
    a = comparacion["acuerdo"]
    st.markdown(f"**Historias decididas nuevas.** De {a['n']}, {en_uso} coincide con la decisión en {a['actual']} y la candidata, en "
                f"{a['nueva']}. La candidata se mide por validación cruzada de {a['partes']} partes: predice cada historia sin haber "
                "aprendido de ella. Las de práctica comparten frases, lo que puede favorecerla.")
    _cambios(comparacion["cambios"])
    if desfase:
        st.warning(f"Después de entrenarla, {desfase} {_plural(desfase, 'historia de la que aprendió cambió', 'historias de las que aprendió cambiaron')} "
                   f"de decisión, se {_plural(desfase, 'reabrió o se borró', 'reabrieron o se borraron')}. Si se corrigió una decisión, conviene rechazarla y entrenar otra.")
    _decidir(candidata, comparacion, sirve)


def _cambios(c):
    if not c["n"]:
        return
    if not c["filas"]:
        st.caption(f"De las {c['n']} historias clínicas ya cargadas, ninguna cambiaría de marca.")
        return
    t = pd.DataFrame(c["filas"])
    n, suben = len(t), int((t.despues >= CORTE).sum())
    partes = [f"{k} {_plural(k, uno, varios)}" for k, uno, varios in (
        (n - suben, "dejaría de marcarse", "dejarían de marcarse"), (suben, "pasaría a marcarse", "pasarían a marcarse")) if k]
    st.markdown(f"**Historias ya cargadas.** De {c['n']}, {n} {_plural(n, 'cambiaría', 'cambiarían')} de marca: {' y '.join(partes)}.")
    st.dataframe(pd.DataFrame({
        "Historia clínica": t.id_epicrisis, "Prob. en uso": t.antes, "Prob. candidata": t.despues,
        "Cambio": ["Pasa a marcarse" if x >= CORTE else "Deja de marcarse" for x in t.despues],
        "La candidata aprendió de ella": ["Sí" if u else "No" for u in t.usada]}),
        hide_index=True, width="stretch", height=min(280, 38 + 35 * n),
        column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Prob. en uso", "Prob. candidata")})
    if t.usada.any():
        st.caption("Si la candidata aprendió de la historia, su cambio no prueba que acierte en otras: para eso son las 400 reservadas.")


def _decidir(candidata, comparacion, sirve):
    """Formulario con el número y la identidad de la versión: lo que se pulsa vale solo para la que se está mirando. La tecla Intro
    no aprueba."""
    v, vista = _identidad(candidata)
    clave = f"{v}_{vista[:12]}"
    peores = ap.empeora(comparacion) if sirve else []
    quien = ("Falta el nombre de quien decide: se escribe en “Revisor”, en la barra lateral" if ap.falta_nombre(_revisor())
             else f"Responsable: {diseno.plano(_revisor())} (se cambia en la barra lateral)")
    with st.form(f"ap_decision_{clave}", enter_to_submit=False):
        st.markdown(f"**Decisión sobre {nombre_version(v, frase=True)}** · {quien}")
        nota = st.text_input("Razón de la decisión (obligatoria)", key=f"ap_nota_{clave}")
        enterado = False
        if peores:
            st.warning("Empeora: " + "; ".join(p[0].lower() + p[1:] for p in peores) + ".")
            enterado = st.checkbox("Se conoce este resultado y, aun así, se aprueba la versión.", key=f"ap_enterado_{clave}")
        c1, c2, _ = st.columns([1.2, 1, 2])
        si = c1.form_submit_button("Aprobar y poner en uso", type="primary", width="stretch", disabled=not sirve)
        no = c2.form_submit_button("Rechazar", width="stretch")
    if si:
        _hacer(ap.aprobar, v, _revisor(), nota, enterado, vista=vista, exito=f"{nombre_version(v)} en uso desde la próxima carga. Las "
               "historias ya cargadas conservan la probabilidad con que se identificaron.")
        st.rerun()
    if no:
        _hacer(ap.rechazar, v, _revisor(), nota, vista=vista, exito=f"{nombre_version(v)} rechazada. El modelo en uso no cambió, y las "
               "decisiones siguen disponibles para la próxima candidata.")
        st.rerun()


# ---------------------------------------------------------------- 4. versiones
def _curva(versiones):
    """Las cuatro medidas de cada versión que estuvo en uso, siempre en las mismas historias reservadas."""
    usadas = versiones[versiones.estado.isin(["vigente", "anterior"])]
    if usadas.empty:
        return
    primera = versiones[versiones.origen == ap.INICIAL].iloc[0].comparacion["medidas"]
    puntos = [("Modelo inicial", {k: m["actual"] for k, m in primera.items()})]
    puntos += [(nombre_version(f.version), {k: m["nueva"] for k, m in f.comparacion["medidas"].items()}) for f in usadas.itertuples()]
    nombres = {k: n + ("" if sube else " (mejor si baja)") for k, (n, sube) in ap.MEDIDAS.items()}
    t = pd.DataFrame([{"version": v, "medida": nombres[k], "valor": x, "rotulo": f"{100 * x:.0f}{NB}%", "exacto": _pct(x)}
                      for v, m in puntos for k, x in m.items()])
    orden = [v for v, _ in puntos]
    base = alt.Chart(t).encode(
        x=alt.X("version:N", sort=orden, title=None, axis=alt.Axis(labelAngle=0, labelPadding=8)),
        y=alt.Y("valor:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelExpr=f"format(100 * datum.value, '.0f') + '{NB}%'", tickCount=5)),
        color=alt.Color("medida:N", title=None, sort=list(nombres.values()), legend=alt.Legend(orient="top", columns=2, labelLimit=420),
                        scale=alt.Scale(domain=list(nombres.values()), range=SERIES[:4])),
        tooltip=[alt.Tooltip("version:N", title="Versión"), alt.Tooltip("medida:N", title="Medida"),
                 alt.Tooltip("exacto:N", title="Valor")])
    extremos = [alt.Chart(t[t.version == v]).mark_text(dx=dx, align=lado, color="#0C2624", fontSize=12).encode(
        x=alt.X("version:N", sort=orden), y="valor:Q", text="rotulo:N")
        for v, dx, lado in ((orden[0], -11, "right"), (orden[-1], 11, "left"))]
    with st.container(border=True, key="panel_curva"):
        st.markdown(f"##### Cómo cambió el modelo en las mismas {practica.N_COMPARACION} historias reservadas")
        st.altair_chart(_legible(alt.layer(base.mark_line(strokeWidth=2), base.mark_point(size=70, filled=True), *extremos)
                                 .properties(height=300)), width="stretch")


def _versiones(versiones, vigente, historial, seguimiento):
    st.html(diseno.seccion("Versiones", f"En uso: {nombre_version(vigente['version'] if vigente else ap.INICIAL, frase=True)}. Cada versión "
                                        "guarda sus ejemplos, su comparación y quién la decidió."))
    _curva(versiones)
    m = versiones.comparacion.map(lambda c: {k: x["nueva"] for k, x in c["medidas"].items()})
    id_correcto = versiones.comparacion.map(lambda c: 100 * c["evento"]["nueva"] if c.get("evento") else None)
    st.dataframe(pd.DataFrame({
        "Versión": versiones.version, "Estado": versiones.estado.map(ap.ESTADOS),
        **{CORTO[k]: m.map(lambda x, k=k: 100 * x[k]) for k in ap.MEDIDAS}, "Id. correcto": id_correcto,
        "Enseñaron": versiones.n_decisiones, "Nuevas": versiones.n_nuevas, "Simuladas": versiones.n_simuladas,
        "Parte de": versiones.origen.map(nombre_version), "Entrenada": versiones.fecha.str.replace("T", " ").str.slice(0, 16),
        "Huella": versiones.sha256.str.slice(0, 16)}),
        hide_index=True, width="stretch",
        column_config={**{CORTO[k]: st.column_config.NumberColumn(format="%.1f %%", help=ap.MEDIDAS[k][0] + ".") for k in ap.MEDIDAS},
                       "Id. correcto": st.column_config.NumberColumn(format="%.1f %%", help="Historias reservadas con evento en que el "
                                                                     "primer Id. de Evento propuesto es correcto."),
                       "Enseñaron": st.column_config.NumberColumn(help="Historias clínicas decididas de las que aprendió, además de "
                                                                  "las 600 iniciales."),
                       "Simuladas": st.column_config.NumberColumn(help="De ellas, las que decidió la simulación y no una persona.")})
    if len(seguimiento):
        st.markdown("**Seguimiento.** Cómo le fue a cada versión con las historias que procesó y que ya se decidieron.")
        s = seguimiento
        st.dataframe(pd.DataFrame({
            "Versión": s.version.map(nombre_version), "Marcadas": s.marcadas, "Con evento": s.con_evento,
            "Valor predictivo positivo": (100 * s.con_evento / s.marcadas).where(s.marcadas > 0),
            "No marcadas revisadas": s.no_marcadas, "Con evento sin marcar": s.no_marcadas_con_evento, "Simuladas": s.simuladas}),
            hide_index=True, width="stretch",
            column_config={"Versión": st.column_config.TextColumn(width=130),
                           "Valor predictivo positivo": st.column_config.NumberColumn(format="%.1f %%")})
    with st.expander("Quién decidió cada versión"):
        st.dataframe(pd.DataFrame({"Fecha": historial.fecha.str.replace("T", " "), "Versión": historial.version.map(nombre_version),
                                   "Acción": historial.accion.map(ap.ACCIONES), "Responsable": historial.responsable, "Razón": historial.nota}),
                     hide_index=True, width="stretch")
    with st.expander("Volver a una versión anterior o empezar de nuevo"):
        _volver(versiones, vigente)
        st.divider()
        _reiniciar()


def _volver(versiones, vigente):
    vistas = dict(_identidad(f) for f in versiones[versiones.estado == "anterior"].to_dict("records"))
    opciones = ([ap.INICIAL] if vigente else []) + list(vistas)
    if not opciones:
        st.caption("Ninguna otra versión estuvo en uso.")
        return
    lista = hashlib.sha256(repr([_identidad(vigente), vistas]).encode()).hexdigest()[:12]
    with st.form(f"ap_volver_{lista}", enter_to_submit=False):                   # si la lista o la versión en uso cambian, se vuelve a elegir
        v = st.selectbox("Volver a", opciones, format_func=nombre_version)
        nota = st.text_input("Razón (obligatoria)", key="ap_nota_volver")
        if st.form_submit_button("Ponerla en uso"):
            _hacer(ap.volver, v, _revisor(), nota, vista=vistas.get(v), desde=ap.identidad(vigente),
                   exito=f"{nombre_version(v)} en uso otra vez.")
            st.rerun()


def _empezar_de_nuevo():
    st.session_state.pop("ap_vista", None)
    try:
        n, h, _ = ap.reiniciar()
    except FALLAS as err:
        _avisar("error", str(err))
        return
    st.session_state["ap_seguro"] = False
    _avisar("info", f"Se borraron {n} {_plural(n, 'versión', 'versiones')} y {h} historias de práctica. El modelo inicial está en uso.")


def _reiniciar():
    seguro = st.checkbox("Borrar todas las versiones y las historias de práctica", key="ap_seguro")
    st.button("Empezar de nuevo con el modelo inicial", disabled=not seguro, key="ap_reiniciar", on_click=_empezar_de_nuevo,
              help="La bitácora se conserva. Las tandas de práctica vuelven a empezar por la primera, con las mismas historias.")


def _reglas():
    with st.expander("Reglas del aprendizaje"):
        st.markdown(f"""
1) Una historia enseña que hay evento si se confirmó al menos uno. Si ninguno se confirmó, enseña que no lo hay solo cuando el
   motivo lo dice. No lo dicen el vínculo posible, el evento equivocado sin el correcto, el ya notificado y “Otro”.
2) Cada historia decidida pesa {ap.PESO:.0f} veces lo que una inicial. Se necesitan {ap.MIN_NUEVAS} historias decididas nuevas o más, de las que
   enseñan.
3) También se validan historias no marcadas, elegidas al azar. Sin ellas, el modelo solo aprendería de lo que él mismo marcó.
4) La comparación usa {practica.N_COMPARACION} historias reservadas, que no entran al entrenamiento. Salen de la misma plantilla y son las mismas en
   todas las tandas. Por ello, no prueba que el modelo acierte con textos distintos, y muchas comparaciones terminan por favorecer
   a la versión que mejor les calza. En un uso real harían falta casos nuevos.
5) “Mejora” y “empeora” exigen que el intervalo de confianza de la diferencia no incluya el cero.
6) Una persona aprueba cada versión, con su nombre y su razón. Si una medida empeora, lo declara.
7) Las historias ya cargadas conservan su probabilidad y la huella del modelo que las procesó.
8) Las historias que cargó un usuario solo enseñan si una persona declara que son inventadas. El sistema no puede comprobarlo.
9) El prototipo no es para aprender de historias clínicas reales. Antes harían falta autorización, protección de los datos,
   revisión por más de una persona y validación clínica.
""")
