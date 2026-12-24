# -*- coding: utf-8 -*-
"""
PANTALLA “APRENDIZAJE” (Streamlit): reunir decisiones, entrenar una versión candidata, compararla con la que está en uso y
decidir. La llama prototipo/app.py; el cálculo y las reglas están en aprendizaje.py, y el aspecto, en diseno.py.
"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from . import almacen, aprendizaje as ap, diseno, practica
from .contrato import CORTE
from .detector import ErrorModelo
from .rutas import ruta_modelo_demo
from .vistas_ciclo import SERIES, TINTE, _legible, _plural, _revisor

NB = "\u00a0"                    # espacio que no se parte, entre la cifra y su unidad
CORTO = {"sensibilidad": "Sensibilidad", "vpp": "Valor predictivo positivo", "previas": "Marcadas por error", "otras": "Otras palabras"}
COLOR_LECTURA = {"mejora": TINTE["bien"], "empeora": TINTE["grave"], "sin diferencia clara": TINTE["neutro"]}


def _avisar(tipo, texto):
    st.session_state["aviso_aprende"] = (tipo, texto)


def _aviso():
    a = st.session_state.pop("aviso_aprende", None)
    if a:
        getattr(st, a[0])(a[1])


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
    """Ejecuta una acción sobre las versiones. Un error de las reglas o del modelo se muestra; no cambia nada."""
    try:
        with almacen.conexion() as con:
            accion(con, *args, **kw)
        _avisar("success", exito)
        return True
    except (ap.ErrorAprendizaje, ErrorModelo) as e:
        _avisar("error", str(e))
        return False


# ---------------------------------------------------------------- pantalla
def tab_aprendizaje(det, error=None):
    st.html(diseno.encabezado(
        "Mejora continua", "Aprendizaje: el modelo aprende de lo que las personas deciden",
        "Cada historia clínica validada en “2 · Validar” sirve de ejemplo. Con las decisiones reunidas se entrena una versión "
        "candidata y se compara con la que está en uso. Una persona la aprueba o la rechaza. El modelo no cambia solo, y "
        "siempre se puede volver a una versión anterior. Es una demostración con historias inventadas: la tesis no evaluó "
        "este aprendizaje."))
    _aviso()
    if not ap.disponible():
        st.info("El aprendizaje solo funciona con el modelo de demostración. El modelo de la tesis no cambia por esta vía.")
        return
    with almacen.conexion() as con:
        vigente, candidata, versiones = ap.en_uso(con), ap.candidata(con), ap.versiones(con)
        d = ap.decisiones(con)
        cargadas = d[(d.excluida == "") & ~d.origen.isin(ap.PROPIAS)]
        incluir = bool(len(cargadas)) and st.session_state.get("ap_usuarios", False)
        e = ap.ejemplos(con, incluir, d)
        tanda = ap.siguiente_tanda(con)
        pendientes = con.execute("""SELECT COUNT(*) FROM identificados JOIN epicrisis USING (id_epicrisis)
                                    WHERE origen = ? AND estado = 'pendiente'""", (almacen.PRACTICA,)).fetchone()[0]
        historial = ap.decisiones_de_versiones(con)
        seguimiento = ap.seguimiento(con, _huella_inicial(), d)
    if det is None:
        st.error(f"{nombre_version(vigente['version']) if vigente else 'El modelo'} no se puede abrir. {error or ''}")
        if vigente:
            _volver(versiones, vigente)
        return
    nuevas = int(e.nueva.sum())
    comparacion = _fila(versiones, candidata["version"]).comparacion if candidata else None
    st.html(diseno.pasos(_recorrido(nuevas, candidata, comparacion)))
    _reunir(det, d, e, nuevas, cargadas, tanda, pendientes)
    _comparar(nuevas, vigente, candidata, comparacion, incluir)
    if len(versiones):
        _versiones(versiones, vigente, historial, seguimiento)
    _reglas()


def _huella_inicial():
    """Huella del modelo inicial, según su ficha: sirve para saber qué versión procesó cada historia."""
    ficha = ruta_modelo_demo().with_suffix(".ficha.json")
    return json.loads(ficha.read_text(encoding="utf-8")).get("sha256") if ficha.exists() else None


def _fila(versiones, version):
    return versiones[versiones.version == int(version)].iloc[0]


def _recorrido(nuevas, candidata, comparacion):
    if candidata:
        lecturas = [m["lectura"] for m in comparacion["medidas"].values()]
        n = {k: lecturas.count(k) for k in COLOR_LECTURA}
        resumen = [f"{n['mejora']} {_plural(n['mejora'], 'medida mejora', 'medidas mejoran')}"] if n["mejora"] else []
        resumen += [f"{n['empeora']} {_plural(n['empeora'], 'empeora', 'empeoran')}"] if n["empeora"] else []
        resumen += [f"{n['sin diferencia clara']} sin diferencia clara"] if n["sin diferencia clara"] else []
        return [("Reunir decisiones", f"{candidata['n_nuevas']} nuevas en esta tanda.", "hecho"),
                ("Entrenar una candidata", f"{nombre_version(candidata['version'])} entrenada.", "hecho"),
                ("Comparar", "; ".join(resumen).capitalize() + ".", "hecho"),
                ("Decidir", "Una persona la aprueba o la rechaza.", "ahora")]
    lista = nuevas >= ap.MIN_NUEVAS
    faltan = ap.MIN_NUEVAS - nuevas
    return [("Reunir decisiones", f"{nuevas} {_plural(nuevas, 'nueva', 'nuevas')}. "
             + ("Alcanza para entrenar." if lista else f"{_plural(faltan, 'Falta', 'Faltan')} {faltan} para el mínimo de {ap.MIN_NUEVAS}."),
             "hecho" if lista else "ahora"),
            ("Entrenar una candidata", "Con las 600 historias iniciales y todas las decisiones reunidas.", "ahora" if lista else "falta"),
            ("Comparar", f"En {practica.N_COMPARACION} historias reservadas que el modelo no usa para aprender.", "falta"),
            ("Decidir", "Una persona la aprueba o la rechaza.", "falta")]


# ---------------------------------------------------------------- 1. reunir decisiones
def _cargar_practica(det):
    r = ap.cargar_practica(det)
    _avisar("success", f"Tanda {r['tanda']} de práctica: {r['historias']} historias inventadas. El modelo en uso marcó {r['marcadas']}. A "
                       f"“2 · Validar” pasaron esas y {r['muestra']} no marcadas, elegidas al azar.")


def _simular():
    n = ap.simular_decisiones()
    _avisar("info", f"Se simularon {n} decisiones con la respuesta que ya traen las historias inventadas. No las tomó una persona.")


def _reunir(det, d, e, nuevas, cargadas, tanda, pendientes):
    st.html(diseno.seccion("Decisiones reunidas", "Una historia clínica enseña cuando todos sus eventos están decididos. Las de "
                                                  "práctica no cuentan en Inicio, en el tablero ni en la Matriz."))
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
            st.checkbox(f"Incluir {len(cargadas)} {_plural(len(cargadas), 'historia cargada', 'historias cargadas')} por usuarios. Confirmo "
                        "que son inventadas y no contienen datos de pacientes.", key="ap_usuarios")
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
        st.button(f"Cargar la tanda {tanda} ({practica.N_TANDA} historias)", key="ap_cargar", on_click=_cargar_practica, args=(det,),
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


def _comparar(nuevas, vigente, candidata, comparacion, incluir):
    en_uso = nombre_version(vigente["version"] if vigente else ap.INICIAL, frase=True)
    if not candidata:
        st.html(diseno.seccion("Versión candidata", f"En uso: {en_uso}. La candidata se entrena desde cero y solo la reemplaza si una "
                                                    "persona la aprueba."))
        faltan = ap.MIN_NUEVAS - nuevas
        if st.button("Entrenar la versión candidata", key="ap_entrenar", type="primary" if faltan <= 0 else "secondary",
                     disabled=faltan > 0, help="Se necesitan 10 decisiones nuevas o más. Tarda unos segundos."):
            with st.spinner("Entrenando la candidata y comparándola con la versión en uso…"):
                try:
                    v = ap.entrenar_candidata(_revisor(), incluir)
                    _avisar("success", f"{nombre_version(v)} entrenada. Espera la decisión de una persona.")
                except (ap.ErrorAprendizaje, ErrorModelo) as err:
                    _avisar("error", str(err))
            st.rerun()
        if faltan > 0:
            st.caption(f"{_plural(faltan, 'Falta 1 decisión nueva', f'Faltan {faltan} decisiones nuevas')} para poder entrenarla.")
        return
    v = int(candidata["version"])
    st.html(diseno.seccion(f"{nombre_version(v)} frente {'a ' + en_uso if vigente else 'al modelo inicial'}",
                           f"Aprendió de {candidata['n_decisiones']} historias decididas: {candidata['n_nuevas']} son nuevas y "
                           f"{candidata['n_simuladas']} tienen decisión simulada. Las dos versiones se miden en las mismas "
                           f"{comparacion['n']} historias inventadas, {comparacion['con_evento']} con evento, que ninguna usó para aprender."))
    st.html(diseno.medidas([(ap.MEDIDAS[k][0], _pct(m["actual"]), _pct(m["nueva"]), m["lectura"], _detalle(k, m))
                            for k, m in comparacion["medidas"].items()]))
    a = comparacion["acuerdo"]
    st.markdown(f"**Decisiones nuevas.** De {a['n']} historias decididas, {en_uso} coincide con la decisión en {a['actual']} y la "
                f"candidata, en {a['nueva']}. La candidata se mide por validación cruzada de {a['partes']} partes: predice cada historia sin "
                "haber aprendido de ella.")
    _cambios(comparacion["cambios"])
    _decidir(v, comparacion)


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


def _decidir(v, comparacion):
    peores = ap.empeora(comparacion)
    with st.form("ap_decision"):
        st.markdown(f"**Decisión sobre {nombre_version(v, frase=True)}** · Responsable: {_revisor()} (se cambia en la barra lateral)")
        nota = st.text_input("Razón de la decisión (obligatoria)", key="ap_nota")
        enterado = False
        if peores:
            st.warning("Empeora: " + "; ".join(p[0].lower() + p[1:] for p in peores) + ".")
            enterado = st.checkbox("Conozco este resultado y, aun así, la apruebo.", key="ap_enterado")
        c1, c2, _ = st.columns([1.2, 1, 2])
        si = c1.form_submit_button("Aprobar y poner en uso", type="primary", width="stretch")
        no = c2.form_submit_button("Rechazar", width="stretch")
    if si:
        _hacer(ap.aprobar, v, _revisor(), nota, enterado, exito=f"{nombre_version(v)} en uso desde la próxima carga. Las historias ya "
               "cargadas conservan la probabilidad con que se identificaron.")
        st.rerun()
    if no:
        _hacer(ap.rechazar, v, _revisor(), nota, exito=f"{nombre_version(v)} rechazada. El modelo en uso no cambió, y las decisiones "
                                                       "siguen disponibles para la próxima candidata.")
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
    t = pd.DataFrame([{"version": v, "medida": nombres[k], "valor": x} for v, m in puntos for k, x in m.items()])
    orden = [v for v, _ in puntos]
    base = alt.Chart(t).encode(
        x=alt.X("version:N", sort=orden, title=None, axis=alt.Axis(labelAngle=0, labelPadding=8)),
        y=alt.Y("valor:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%", tickCount=5)),
        color=alt.Color("medida:N", title=None, sort=list(nombres.values()), legend=alt.Legend(orient="top", columns=2, labelLimit=420),
                        scale=alt.Scale(domain=list(nombres.values()), range=SERIES[:4])),
        tooltip=[alt.Tooltip("version:N", title="Versión"), alt.Tooltip("medida:N", title="Medida"),
                 alt.Tooltip("valor:Q", title="Valor", format=".1%")])
    extremos = [alt.Chart(t[t.version == v]).mark_text(dx=dx, align=lado, color="#0C2624", fontSize=12).encode(
        x=alt.X("version:N", sort=orden), y="valor:Q", text=alt.Text("valor:Q", format=".0%"))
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
    st.dataframe(pd.DataFrame({
        "Versión": versiones.version, "Estado": versiones.estado.map(ap.ESTADOS),
        **{CORTO[k]: m.map(lambda x, k=k: 100 * x[k]) for k in ap.MEDIDAS},
        "Enseñaron": versiones.n_decisiones, "Nuevas": versiones.n_nuevas, "Simuladas": versiones.n_simuladas,
        "Parte de": versiones.origen.map(nombre_version), "Entrenada": versiones.fecha.str.replace("T", " ").str.slice(0, 16),
        "Huella": versiones.sha256.str.slice(0, 16)}),
        hide_index=True, width="stretch",
        column_config={**{CORTO[k]: st.column_config.NumberColumn(format="%.1f %%", help=ap.MEDIDAS[k][0] + ".") for k in ap.MEDIDAS},
                       "Enseñaron": st.column_config.NumberColumn(help="Historias clínicas decididas de las que aprendió."),
                       "Simuladas": st.column_config.NumberColumn(help="De ellas, las que decidió la simulación y no una persona.")})
    if len(seguimiento):
        st.markdown("**Seguimiento.** Cómo le fue a cada versión con las historias que procesó y que ya se decidieron.")
        s = seguimiento
        st.dataframe(pd.DataFrame({
            "Versión": s.version.map(nombre_version), "Marcadas": s.marcadas, "Con evento": s.con_evento,
            "Valor predictivo positivo": (100 * s.con_evento / s.marcadas).where(s.marcadas > 0),
            "No marcadas revisadas": s.no_marcadas, "Con evento sin marcar": s.no_marcadas_con_evento, "Simuladas": s.simuladas}),
            hide_index=True, width="stretch",
            column_config={"Valor predictivo positivo": st.column_config.NumberColumn(format="%.1f %%")})
    with st.expander("Quién decidió cada versión"):
        st.dataframe(pd.DataFrame({"Fecha": historial.fecha.str.replace("T", " "), "Versión": historial.version.map(nombre_version),
                                   "Acción": historial.accion.map(ap.ACCIONES), "Responsable": historial.responsable, "Razón": historial.nota}),
                     hide_index=True, width="stretch")
    with st.expander("Volver a una versión anterior o empezar de nuevo"):
        _volver(versiones, vigente)
        st.divider()
        _reiniciar()


def _volver(versiones, vigente):
    opciones = ([ap.INICIAL] if vigente else []) + versiones[versiones.estado == "anterior"].version.tolist()
    if not opciones:
        st.caption("Ninguna otra versión estuvo en uso.")
        return
    with st.form("ap_volver"):
        v = st.selectbox("Volver a", opciones, format_func=nombre_version)
        nota = st.text_input("Razón (obligatoria)", key="ap_nota_volver")
        if st.form_submit_button("Ponerla en uso"):
            _hacer(ap.volver, v, _revisor(), nota, exito=f"{nombre_version(v)} en uso otra vez.")
            st.rerun()


def _empezar_de_nuevo():
    n, h = ap.reiniciar()
    st.session_state["ap_seguro"] = False
    _avisar("info", f"Se borraron {n} {_plural(n, 'versión', 'versiones')} y {h} historias de práctica. El modelo inicial está en uso.")


def _reiniciar():
    seguro = st.checkbox("Borrar todas las versiones y las historias de práctica", key="ap_seguro")
    st.button("Empezar de nuevo con el modelo inicial", disabled=not seguro, key="ap_reiniciar", on_click=_empezar_de_nuevo,
              help="La bitácora se conserva. Las tandas de práctica vuelven a empezar por la primera, con las mismas historias.")


def _reglas():
    with st.expander("Reglas del aprendizaje"):
        st.markdown(f"""
1) Una historia enseña que hay evento si se confirmó al menos uno. Enseña que no lo hay si ninguno se confirmó y el motivo lo
   dice. Los motivos “vínculo posible (C2)”, “ya estaba notificado” y “otro” no enseñan.
2) Cada decisión pesa {ap.PESO:.0f} veces lo que una historia inicial. Se necesitan {ap.MIN_NUEVAS} decisiones nuevas o más.
3) También se validan historias no marcadas, elegidas al azar. Sin ellas, el modelo solo aprendería de lo que él mismo marcó.
4) La comparación usa {practica.N_COMPARACION} historias reservadas. Son las mismas en todas las tandas, de modo que muchas comparaciones
   terminan por favorecer a la versión que mejor les calza. En un uso real harían falta casos nuevos.
5) “Mejora” y “empeora” exigen que el intervalo de confianza de la diferencia no incluya el cero.
6) Una persona aprueba cada versión, con su nombre y su razón. Si una medida empeora, lo declara.
7) Las historias ya cargadas conservan su probabilidad y la huella del modelo que las procesó.
8) Aprender de historias clínicas reales exigiría autorización, protección de datos, revisión por más de una persona y
   validación clínica. Este prototipo no lo hace.
""")
