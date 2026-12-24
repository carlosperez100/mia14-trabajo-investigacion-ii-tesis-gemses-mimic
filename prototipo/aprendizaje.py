# -*- coding: utf-8 -*-
"""
APRENDIZAJE POR TANDAS: el modelo de demostración aprende de lo que las personas deciden en “2 · Validar”.

El modelo no cambia solo. El recorrido tiene cuatro pasos y el tercero lo da una persona:
  1. reunir: cada historia clínica con todos sus eventos decididos es un ejemplo (decisiones());
  2. entrenar una candidata: con MIN_NUEVAS decisiones nuevas o más, se entrena otra versión desde cero, con las 600
     historias iniciales y todas las decisiones acumuladas, y se compara con la versión en uso (entrenar_candidata());
  3. decidir: una persona la aprueba o la rechaza, con su nombre y una nota (aprobar(), rechazar());
  4. poder volver: se conserva cada versión con los ejemplos de los que aprendió, y se puede volver a una anterior o al
     modelo inicial (volver()).

La comparación usa 400 historias reservadas, con frases que no están en el entrenamiento ni en las tandas de práctica
(prototipo/practica.py). Esas historias son las mismas en todas las tandas: comparar muchas versiones con ellas termina por
favorecer a la que mejor les calza. En un uso real harían falta casos nuevos en cada comparación.

Solo funciona con el modelo de demostración y con historias inventadas. El modelo de la tesis no aprende por esta vía: la
tesis no evaluó el aprendizaje continuo. Las historias que cargó un usuario solo se usan si una persona confirma que son
inventadas.
"""
import hashlib
import json
import threading
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import almacen, anexo02_texto, contrato, detector, modelo_demo, practica, revision
from .entrenar_local import construir_pipeline, entrenar
from .rutas import dir_versiones, ruta_modelo_local

PESO = 5.0                      # peso de cada decisión frente a 1 de cada historia inicial. Se probaron 1, 3, 5 y 10, y se
                                # tomó uno intermedio, sin buscar el mejor
MIN_NUEVAS = 10                 # decisiones nuevas para entrenar una candidata
PARTE_MUESTRA = 0.25            # parte de cada tanda de práctica que se toma, al azar, de las historias no marcadas
PARTES = 5                      # validación cruzada de las decisiones nuevas
REPETICIONES = 2000             # remuestreos del intervalo de la diferencia
MAX_HISTORIAS = 1000            # historias cargadas en las que se busca si cambia la marca
SIMULACION = "Simulación"       # revisor de las decisiones simuladas; se cuentan aparte
INICIAL = 0                     # número del modelo inicial (modelo_demo.joblib)
ESTADOS = {"candidata": "Candidata", "vigente": "En uso", "anterior": "Anterior", "rechazada": "Rechazada"}
ACCIONES = {"entrenada": "Entrenada", "aprobada": "Aprobada", "rechazada": "Rechazada", "restituida": "Se volvió a ella"}
# Motivos de “2 · Validar” que dicen que la historia no tiene un evento adverso de esa hospitalización
SIN_EVENTO = {revision.MOTIVOS_SIN_EVENTO[k] for k in ("sin_dano", "C1", "D3")} | {revision.MOTIVO_OTRO_EVENTO}
REPETIDA = "Texto repetido: ya cuenta en otra historia"
# Origen de las historias inventadas por el propio prototipo; las demás las cargó un usuario
PROPIAS = ("demo", almacen.PRACTICA)
MEDIDAS = {      # clave: (nombre, si es mejor que suba)
    "sensibilidad": ("Sensibilidad", True),
    "vpp": ("Valor predictivo positivo", True),
    "previas": ("Marcadas por error: el daño ya venía al ingreso", False),
    "otras": ("Eventos escritos con otras palabras que detecta", True),
}
_CANDADO = threading.Lock()     # una sola persona entrena a la vez (el servidor tiene una sola base)


class ErrorAprendizaje(ValueError):
    pass


def disponible():
    """El aprendizaje solo actúa sobre el modelo de demostración: con el modelo local de MIMIC-IV queda apagado."""
    return ruta_modelo_local() is None


def huella_texto(texto):
    return hashlib.sha256(revision.normalizar(texto).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- versión en uso
def en_uso(con):
    """Fila de la versión aprendida que está en uso, o None si es el modelo inicial."""
    return con.execute("SELECT * FROM versiones_modelo WHERE estado = 'vigente'").fetchone()


def candidata(con):
    return con.execute("SELECT * FROM versiones_modelo WHERE estado = 'candidata'").fetchone()


def como_abrir(fila):
    """Argumentos de detector.cargar(): la ruta y las dos huellas que guarda la base; con None, el modelo activo."""
    if fila is None:
        return detector.ruta_activa(), None, None
    return dir_versiones() / fila["archivo"], fila["sha256"], fila["sha256_anexo02"]


def modelo_en_uso():
    """(fila o None, argumentos de detector.cargar()) del modelo con que trabajan la aplicación y el lote: la versión
    aprendida que está en uso o, si no hay, el modelo activo. Si esa versión no se puede abrir, detector.cargar() se detiene:
    cambiar de modelo lo decide una persona."""
    fila = None
    if disponible():
        with almacen.conexion() as con:
            fila = en_uso(con)
    return fila, como_abrir(fila)


def detector_en_uso():
    return detector.cargar(*modelo_en_uso()[1])


# ---------------------------------------------------------------- 1. decisiones que sirven de ejemplo
def _motivo_de_exclusion(filas):
    """Por qué una historia no enseña: le falta una decisión o ninguna de sus decisiones dice si hubo evento."""
    if (filas.estado == "pendiente").any():
        return "Le falta decidir un evento"
    if (filas.estado == "confirmado").any():
        return ""
    for motivo, texto in ((revision.MOTIVOS_SIN_EVENTO["C2"], "Vínculo posible (C2): requiere adjudicación"),
                          (revision.MOTIVO_NOTIFICADO, "Ya estaba notificado por otra vía"), ("Otro", "Motivo “Otro”")):
        if (filas.motivo == motivo).any():
            return texto
    return "" if set(filas.motivo) <= SIN_EVENTO else "Motivo no reconocido"


def decisiones(con):
    """Una fila por historia con alguna decisión: y (1 si se confirmó al menos un evento), los Id. confirmados, si fue
    simulada y, si no sirve de ejemplo, el motivo en “excluida”.

    La historia que tiene un evento confirmado y otro ya notificado enseña los dos. No sirven las que tienen un evento
    pendiente, las que solo tienen motivos que no dicen si hubo evento, y las de texto igual con decisiones distintas. Un
    mismo texto cuenta una vez. No se usan los eventos del registro detallado (manual de anotación v2)."""
    t = pd.read_sql_query("""SELECT i.id_epicrisis, i.id_ev, i.estado, i.id_ev_final, i.motivo, i.revisor, i.fecha_decision,
                                    e.texto, e.variables, e.origen
                             FROM identificados i JOIN epicrisis e USING (id_epicrisis) ORDER BY i.id""", con)
    decididas = set(t[t.estado != "pendiente"].id_epicrisis)
    filas = []
    for id_epicrisis, g in t[t.id_epicrisis.isin(decididas)].groupby("id_epicrisis", sort=False):
        excluida = _motivo_de_exclusion(g)
        ids = set(g[g.estado == "confirmado"].id_ev_final.dropna().astype(int))
        if ids:
            ids |= set(g[g.motivo == revision.MOTIVO_NOTIFICADO].id_ev.dropna().astype(int))
        filas.append({"huella": huella_texto(g.texto.iloc[0]), "id_epicrisis": id_epicrisis, "texto": g.texto.iloc[0],
                      "variables": g.variables.iloc[0], "y": int(bool(ids)), "id_ev": ";".join(str(i) for i in sorted(ids)),
                      "simulada": int((g.revisor == SIMULACION).any()), "origen": g.origen.iloc[0],
                      "excluida": excluida})
    d = pd.DataFrame(filas, columns=["huella", "id_epicrisis", "texto", "variables", "y", "id_ev", "simulada", "origen", "excluida"])
    if d.empty:
        return d
    d.loc[(d.excluida == "") & d.huella.isin(_huellas_reservadas()), "excluida"] = "Su texto está en el conjunto reservado"
    validas = d[d.excluida == ""]
    for _, g in validas.groupby("huella"):
        if len(g) > 1:
            if g[["y", "id_ev"]].drop_duplicates().shape[0] > 1:
                d.loc[g.index, "excluida"] = "El mismo texto tiene decisiones distintas"
            else:
                d.loc[g.index[1:], "excluida"] = REPETIDA
    return d


def ejemplos(con, incluir_usuarios=False, d=None):
    """Ejemplos de la próxima versión: los de la versión en uso, puestos al día con las decisiones de ahora. La columna
    “nueva” señala los que la versión en uso no conoce o conoce con otra decisión. Si una decisión se reabrió, cambió o dejó
    de servir, el ejemplo anterior se retira; si la historia se borró, se conserva el que guarda la versión."""
    d = decisiones(con) if d is None else d
    actuales = d[(d.excluida == "") & (incluir_usuarios | d.origen.isin(PROPIAS))]
    fila = en_uso(con)
    previos = pd.read_sql_query("SELECT huella, id_epicrisis, texto, variables, y, id_ev, simulada, origen FROM ejemplos_version "
                                "WHERE version = ?", con, params=(int(fila["version"]) if fila else -1,))
    conocidos = {(f.huella, int(f.y), f.id_ev) for f in previos.itertuples()}
    retirados = set(d[~d.excluida.isin(["", REPETIDA])].huella)
    retirados |= {f.huella for f in d[d.excluida == ""].itertuples() if (f.huella, int(f.y), f.id_ev) not in conocidos}
    if len(previos):
        retirados |= {huella_texto(r[0]) for r in con.execute(
            """SELECT e.texto FROM epicrisis e JOIN identificados i USING (id_epicrisis) GROUP BY e.id_epicrisis
               HAVING SUM(i.estado != 'pendiente') = 0""")}
    conserva = previos[~previos.huella.isin(set(actuales.huella) | retirados)]
    todo = _juntar(conserva, actuales.drop(columns="excluida"))
    todo["nueva"] = [(f.huella, int(f.y), f.id_ev) not in conocidos for f in todo.itertuples()]
    return todo


def _juntar(*tablas):
    """Une las tablas que tienen filas; si ninguna tiene, devuelve la primera, vacía y con sus columnas."""
    llenas = [t for t in tablas if len(t)]
    return pd.concat(llenas, ignore_index=True) if llenas else tablas[0].reset_index(drop=True)


# ---------------------------------------------------------------- 2. versión candidata
def _tabla(d):
    """Tabla del contrato (texto y 18 variables) de unos ejemplos guardados."""
    return contrato.a_tabla([contrato.Epicrisis(f.id_epicrisis, f.texto, json.loads(f.variables)) for f in d.itertuples()])


def _iniciales():
    d = modelo_demo.generar_epicrisis()
    eps = [contrato.Epicrisis(f"INICIAL-{i}", f["text"], {k: f[k] for k in contrato.VARIABLES})
           for i, f in enumerate(d.to_dict("records"), start=1)]
    return contrato.a_tabla(eps), d.y.to_numpy(dtype=int), d.id_ev.tolist()


@lru_cache(maxsize=1)
def _reservadas():
    return practica.historias(practica.N_COMPARACION, practica.SEMILLA_COMPARACION, "comparacion")


@lru_cache(maxsize=1)
def _huellas_reservadas():
    return frozenset(huella_texto(x) for x in _reservadas().text)


def _tabla_reservadas(d):
    return contrato.a_tabla([contrato.Epicrisis(f"RESERVA-{i}", f["text"], {k: f[k] for k in contrato.VARIABLES})
                             for i, f in enumerate(d.to_dict("records"), start=1)])


def _lectura(li, ls, sube_es_mejor):
    if li > 0:
        return "mejora" if sube_es_mejor else "empeora"
    if ls < 0:
        return "empeora" if sube_es_mejor else "mejora"
    return "sin diferencia clara"


def medir(y, previa, otras, marca_actual, marca_nueva):
    """Las cuatro medidas de cada versión en las mismas historias, con la diferencia y su intervalo de confianza del 95 %
    (percentiles de un remuestreo de historias, el mismo para las dos versiones)."""
    y, previa, otras, a, b = (np.asarray(v, dtype=bool) for v in (y, previa, otras, marca_actual, marca_nueva))
    n = len(y)
    pesos = np.random.default_rng(modelo_demo.SEMILLA).multinomial(n, np.full(n, 1 / n), size=REPETICIONES).astype(float)
    casos = {"sensibilidad": lambda m: (m & y, y), "vpp": lambda m: (m & y, m),
             "previas": lambda m: (m & previa & ~y, previa & ~y), "otras": lambda m: (m & otras, otras)}
    salida = {}
    for clave, caso in casos.items():
        (na, da), (nb, db) = caso(a), caso(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            va, vb = na.sum() / da.sum(), nb.sum() / db.sum()
            dif = (pesos @ nb) / (pesos @ db) - (pesos @ na) / (pesos @ da)
        li, ls = (float(x) for x in np.nanpercentile(dif, [2.5, 97.5]))
        salida[clave] = {"actual": round(float(va), 4), "nueva": round(float(vb), 4), "n_actual": int(da.sum()),
                         "n_nueva": int(db.sum()), "li": round(li, 4), "ls": round(ls, 4),
                         "lectura": _lectura(li, ls, MEDIDAS[clave][1])}
    return salida


def _acuerdo(actual, nuevas, resto, inicial):
    """Decisiones nuevas en que cada versión coincide con la persona. La candidata se mide por validación cruzada: cada parte
    la predice un modelo que no la usó para aprender."""
    Xi, yi, _ = inicial
    Xn, yn = _tabla(nuevas), nuevas.y.to_numpy(dtype=int)
    Xr, yr = _tabla(resto), resto.y.to_numpy(dtype=int)
    marca = np.zeros(len(yn), dtype=bool)
    for tr, te in KFold(PARTES, shuffle=True, random_state=modelo_demo.SEMILLA).split(Xn):
        pipe, _, _ = construir_pipeline()
        X = _juntar(Xi, Xr, Xn.iloc[tr])
        y = np.r_[yi, yr, yn[tr]]
        pipe.fit(X, y, clf__sample_weight=np.r_[np.ones(len(yi)), np.full(len(y) - len(yi), PESO)])
        marca[te] = pipe.predict_proba(Xn.iloc[te])[:, 1] >= contrato.CORTE
    antes = actual.probabilidades(Xn) >= contrato.CORTE
    return {"n": int(len(yn)), "actual": int((antes == yn).sum()), "nueva": int((marca == yn).sum()), "partes": PARTES}


def _cambios(con, actual, nueva, usadas):
    """Historias cargadas cuya marca cambia con la candidata, sin las de práctica. “usada” dice si la candidata aprendió de esa
    misma historia: en ese caso, el cambio no prueba que acierte en otras."""
    t = pd.read_sql_query("SELECT id_epicrisis, texto, variables FROM epicrisis WHERE origen != ? ORDER BY creado DESC, id_epicrisis "
                          "LIMIT ?", con, params=(almacen.PRACTICA, MAX_HISTORIAS))
    if t.empty:
        return {"n": 0, "filas": []}
    X = _tabla(t)
    p, q = actual.probabilidades(X), nueva.probabilidades(X)
    filas = [{"id_epicrisis": i, "antes": round(float(a), 4), "despues": round(float(b), 4), "usada": huella_texto(x) in usadas}
             for i, x, a, b in zip(t.id_epicrisis, t.texto, p, q) if (a >= contrato.CORTE) != (b >= contrato.CORTE)]
    return {"n": int(len(t)), "filas": sorted(filas, key=lambda f: f["id_epicrisis"])}


def entrenar_candidata(responsable, incluir_usuarios=False):
    """Entrena una versión candidata con las decisiones acumuladas, la compara con la versión en uso y la deja a la espera de
    una persona. Devuelve su número."""
    responsable = str(responsable or "").strip() or "Sin nombre"
    if not disponible():
        raise ErrorAprendizaje("El aprendizaje solo funciona con el modelo de demostración.")
    if not _CANDADO.acquire(blocking=False):
        raise ErrorAprendizaje("Otra persona está entrenando una versión. Se espera a que termine.")
    try:
        with almacen.conexion() as con:
            if candidata(con) is not None:
                raise ErrorAprendizaje("Hay una versión candidata sin decidir. Primero se aprueba o se rechaza.")
            d = ejemplos(con, incluir_usuarios)
            fila = en_uso(con)
            version = int(con.execute("SELECT COALESCE(MAX(version), 0) FROM versiones_modelo").fetchone()[0]) + 1
        nuevas = d[d.nueva]
        if len(nuevas) < MIN_NUEVAS:
            raise ErrorAprendizaje(f"Hay {len(nuevas)} decisiones nuevas y se necesitan {MIN_NUEVAS} o más.")
        actual = detector.cargar(*como_abrir(fila))
        origen = int(fila["version"]) if fila is not None else INICIAL

        inicial = Xi, yi, ids_i = _iniciales()
        X = _juntar(Xi, _tabla(d))
        y = np.r_[yi, d.y.to_numpy(dtype=int)]
        ruta = dir_versiones() / f"version_{version:03d}.joblib"
        firma = hashlib.sha256("\n".join(sorted(f"{f.huella};{f.y};{f.id_ev}" for f in d.itertuples())).encode()).hexdigest()
        ficha = entrenar(X, y, ruta, "demostracion",
                         {"datos": "historias clínicas inventadas y decisiones de “2 · Validar” (prototipo/aprendizaje.py)",
                          "version": version, "parte_de": origen, "modelo_de_partida_sha256": actual.sha256,
                          "historias_iniciales": len(yi), "decisiones": len(d), "decisiones_nuevas": len(nuevas),
                          "decisiones_simuladas": int(d.simulada.sum()), "peso_por_decision": PESO, "ejemplos_sha256": firma},
                         idioma=modelo_demo.IDIOMA, pesos=np.r_[np.ones(len(yi)), np.full(len(d), PESO)])
        ficha2 = anexo02_texto.entrenar(X.text, ids_i + d.id_ev.tolist(), anexo02_texto.ruta_companero(ruta), ficha["sha256"],
                                        idioma=modelo_demo.IDIOMA)
        nueva = detector.cargar(ruta, ficha["sha256"], ficha2["sha256"])

        r = _reservadas()
        Xr = _tabla_reservadas(r)
        previa, otras = (r.id_previo > 0).to_numpy(), r.dificultad.str.contains("otras palabras").to_numpy()
        comparacion = {"n": len(r), "con_evento": int(r.y.sum()),
                       "medidas": medir(r.y, previa, otras, actual.probabilidades(Xr) >= contrato.CORTE,
                                        nueva.probabilidades(Xr) >= contrato.CORTE),
                       "acuerdo": _acuerdo(actual, nuevas, d[~d.nueva], inicial)}
        with almacen.conexion() as con:
            comparacion["cambios"] = _cambios(con, actual, nueva, set(d.huella))
            con.execute("INSERT INTO versiones_modelo VALUES (?, 'candidata', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (version, ruta.name, ficha["sha256"], ficha2["sha256"], origen, len(d), len(nuevas), int(d.simulada.sum()),
                         int((~d.origen.isin(PROPIAS)).sum()), json.dumps(comparacion, ensure_ascii=False), responsable,
                         almacen._ahora()))
            con.executemany("INSERT INTO ejemplos_version VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [(version, f.huella, f.id_epicrisis, f.texto, f.variables, int(f.y), f.id_ev, int(f.simulada), f.origen)
                             for f in d.itertuples()])
            _anotar(con, version, "entrenada", responsable, f"{len(d)} decisiones, {len(nuevas)} nuevas"
                    + ("; incluye historias cargadas por usuarios, con la confirmación de que son inventadas" if incluir_usuarios else ""))
        return version
    finally:
        _CANDADO.release()


# ---------------------------------------------------------------- 3. decisión de una persona y 4. vuelta atrás
def _anotar(con, version, accion, responsable, nota):
    con.execute("INSERT INTO decisiones_version (fecha, version, accion, responsable, nota) VALUES (?, ?, ?, ?, ?)",
                (almacen._ahora(), int(version), accion, responsable, nota))
    almacen.registrar(con, f"version_{accion}", None, f"version={version}; responsable={responsable}")


def _exigir(responsable, nota):
    responsable, nota = str(responsable or "").strip(), str(nota or "").strip()
    if not responsable or not nota:
        raise ErrorAprendizaje("Se escriben el nombre de quien decide y una nota con la razón.")
    if responsable == SIMULACION:
        raise ErrorAprendizaje("Una versión la decide una persona: se escribe su nombre.")
    return responsable, nota


def empeora(comparacion):
    """Nombres de las medidas que empeoran con claridad (el intervalo de la diferencia no incluye el cero)."""
    return [MEDIDAS[k][0] for k, m in comparacion["medidas"].items() if m["lectura"] == "empeora"]


def aprobar(con, version, responsable, nota, enterado=False):
    """La candidata pasa a ser la versión en uso. Si alguna medida empeora, se exige que la persona declare que lo sabe."""
    responsable, nota = _exigir(responsable, nota)
    f = candidata(con)
    if f is None or int(f["version"]) != int(version):
        raise ErrorAprendizaje("Esa versión ya no espera una decisión.")
    fila = en_uso(con)
    if (int(fila["version"]) if fila is not None else INICIAL) != int(f["origen"]):
        raise ErrorAprendizaje("La versión en uso cambió después de entrenar la candidata: la comparación ya no vale. Se rechaza y "
                               "se entrena otra.")
    peores = empeora(json.loads(f["comparacion"]))
    if peores and not enterado:
        raise ErrorAprendizaje("Empeora: " + "; ".join(peores) + ". Para aprobarla se marca que se conoce este resultado.")
    detector.cargar(*como_abrir(f))        # si el archivo cambió o falta, no entra en uso
    con.execute("UPDATE versiones_modelo SET estado = 'anterior' WHERE estado = 'vigente'")
    con.execute("UPDATE versiones_modelo SET estado = 'vigente' WHERE version = ?", (int(version),))
    _anotar(con, version, "aprobada", responsable, nota + (f" (se aprobó aunque empeora: {'; '.join(peores)})" if peores else ""))


def rechazar(con, version, responsable, nota):
    responsable, nota = _exigir(responsable, nota)
    f = candidata(con)
    if f is None or int(f["version"]) != int(version):
        raise ErrorAprendizaje("Esa versión ya no espera una decisión.")
    con.execute("UPDATE versiones_modelo SET estado = 'rechazada' WHERE version = ?", (int(version),))
    _anotar(con, version, "rechazada", responsable, nota)


def volver(con, version, responsable, nota):
    """Vuelve a poner en uso una versión anterior o el modelo inicial (0)."""
    responsable, nota = _exigir(responsable, nota)
    version = int(version)
    if version != INICIAL:
        f = con.execute("SELECT * FROM versiones_modelo WHERE version = ? AND estado = 'anterior'", (version,)).fetchone()
        if f is None:
            raise ErrorAprendizaje("Solo se vuelve a una versión que ya estuvo en uso.")
        detector.cargar(*como_abrir(f))
    elif en_uso(con) is None:
        raise ErrorAprendizaje("El modelo inicial ya está en uso.")
    con.execute("UPDATE versiones_modelo SET estado = 'anterior' WHERE estado = 'vigente'")
    con.execute("UPDATE versiones_modelo SET estado = 'vigente' WHERE version = ?", (version,))
    _anotar(con, version, "restituida", responsable, nota)


def reiniciar():
    """Borra las versiones con sus archivos y las historias de práctica, y vuelve al modelo inicial. La bitácora se conserva."""
    with _CANDADO:
        with almacen.conexion() as con:
            n = con.execute("SELECT COUNT(*) FROM versiones_modelo").fetchone()[0]
            for tabla in ("ejemplos_version", "versiones_modelo", "decisiones_version"):
                con.execute(f"DELETE FROM {tabla}")
            h = con.execute("DELETE FROM epicrisis WHERE origen = ?", (almacen.PRACTICA,)).rowcount
            almacen.registrar(con, "aprendizaje_reiniciado", None, f"versiones={n}; historias_de_practica={h}")
        for archivo in dir_versiones().glob("version_*"):
            archivo.unlink()
    return n, h


# ---------------------------------------------------------------- historial y seguimiento
def versiones(con):
    t = pd.read_sql_query("SELECT * FROM versiones_modelo ORDER BY version", con)
    t["comparacion"] = t.comparacion.map(json.loads)
    return t


def decisiones_de_versiones(con):
    return pd.read_sql_query("SELECT fecha, version, accion, responsable, nota FROM decisiones_version ORDER BY id DESC", con)


def seguimiento(con, sha_inicial, d=None):
    """Por versión, cómo le fue con las historias que procesó y que ya se decidieron: marcadas, marcadas con evento, no
    marcadas revisadas y, de ellas, las que sí tenían evento."""
    d = decisiones(con) if d is None else d
    d = d[d.excluida.isin(["", REPETIDA])]
    if d.empty:
        return pd.DataFrame(columns=["version", "marcadas", "con_evento", "no_marcadas", "no_marcadas_con_evento", "simuladas"])
    u = pd.read_sql_query("""SELECT id_epicrisis, marca, modelo_sha256 FROM detecciones
                             WHERE id IN (SELECT MAX(id) FROM detecciones GROUP BY id_epicrisis)""", con)
    numero = {f["sha256"]: int(f["version"]) for f in con.execute("SELECT version, sha256 FROM versiones_modelo")}
    numero[sha_inicial] = INICIAL
    d = d.merge(u, on="id_epicrisis").assign(version=lambda x: x.modelo_sha256.map(numero)).dropna(subset="version")
    filas = []
    for v, g in d.groupby("version"):
        m = g.marca == 1
        filas.append({"version": int(v), "marcadas": int(m.sum()), "con_evento": int(g.y[m].sum()), "no_marcadas": int((~m).sum()),
                      "no_marcadas_con_evento": int(g.y[~m].sum()), "simuladas": int(g.simulada.sum())})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- tandas de práctica y decisiones simuladas
def siguiente_tanda(con):
    ids = [r[0] for r in con.execute("SELECT id_epicrisis FROM epicrisis WHERE origen = ?", (almacen.PRACTICA,))]
    ids += [r[0] for r in con.execute("SELECT id_epicrisis FROM ejemplos_version WHERE origen = ?", (almacen.PRACTICA,))]
    return max([practica.numero_de(i) or 0 for i in ids], default=0) + 1


def cargar_practica(det):
    """Carga la tanda de práctica que sigue, la procesa con el modelo en uso y pasa a “2 · Validar” las marcadas y una muestra
    al azar de las no marcadas. Sin esa muestra, el modelo solo aprendería de lo que él mismo marcó."""
    if not disponible() or not det.es_demo:
        raise ErrorAprendizaje("Las historias de práctica solo se cargan con el modelo de demostración.")
    with almacen.conexion() as con:
        numero = siguiente_tanda(con)
        t = practica.tanda(numero)
        dets, _ = detector.detectar(det, [ep for ep, _, _ in t.values()])
        eps = [ep for ep, _, _ in t.values()]
        omitidas = set(almacen.guardar_lote(con, eps, dets, almacen.PRACTICA, accion="practica_cargada"))
        dets = [d for d in dets if d.id_epicrisis not in omitidas]
        con_filas = {r[0] for r in con.execute("SELECT DISTINCT id_epicrisis FROM identificados")}
        a_validar = [d for d in dets if d.id_epicrisis in con_filas]
        libres = [d.id_epicrisis for d in dets if d.id_epicrisis not in con_filas]
        k = min(len(libres), round(len(a_validar) * PARTE_MUESTRA / (1 - PARTE_MUESTRA)))
        muestra = np.random.default_rng(practica.SEMILLA_TANDA + numero).choice(libres, size=k, replace=False) if k else []
        con.executemany("INSERT INTO identificados (id_epicrisis, id_ev, probabilidad, fuente, creado) "
                        "VALUES (?, NULL, NULL, 'muestra', ?)", [(str(i), almacen._ahora()) for i in muestra])
        almacen.registrar(con, "practica_muestra", None, f"tanda={numero}; marcadas={len(a_validar)}; muestra_no_marcadas={k}")
    return {"tanda": numero, "historias": len(dets), "marcadas": len(a_validar), "muestra": int(k)}


def simular_decisiones():
    """Decide lo pendiente de las historias de práctica con la etiqueta inventada de cada una, que se vuelve a calcular con la
    semilla. Sirve para mostrar el recorrido completo; queda a nombre de “Simulación” y no reemplaza a quien valida."""
    n = 0
    with almacen.conexion() as con:
        filas = con.execute("""SELECT i.id, i.id_epicrisis, i.id_ev FROM identificados i JOIN epicrisis e USING (id_epicrisis)
                               WHERE e.origen = ? AND i.estado = 'pendiente' ORDER BY i.id""", (almacen.PRACTICA,)).fetchall()
        tandas = {k: practica.tanda(k) for k in {practica.numero_de(f["id_epicrisis"]) for f in filas} if k}
        for id_epicrisis in dict.fromkeys(f["id_epicrisis"] for f in filas):
            ep, ids, id_previo = tandas[practica.numero_de(id_epicrisis)][id_epicrisis]
            servicio, hoy = str(ep.variables.get("servicio") or "Sin dato"), almacen._ahora()[:10]
            # lo que ya decidió una persona no se toca ni se contradice
            decididos = {r[0] for r in con.execute("""SELECT COALESCE(id_ev_final, id_ev) FROM identificados
                                                      WHERE id_epicrisis = ? AND estado != 'pendiente'""", (id_epicrisis,))}
            faltan = [i for i in ids if i not in decididos]
            propias = [f for f in filas if f["id_epicrisis"] == id_epicrisis]
            for f in sorted(propias, key=lambda x: x["id_ev"] is None):       # primero las que traen un Id. propuesto
                if f["id_ev"] in faltan or (f["id_ev"] is None and faltan):
                    final = f["id_ev"] if f["id_ev"] is not None else faltan[0]
                    faltan.remove(final)
                    almacen.confirmar(con, f["id"], final, "Hospitalización", servicio, hoy, SIMULACION)
                else:
                    previa = id_previo and f["id_ev"] in (None, id_previo)
                    motivo = revision.MOTIVOS_SIN_EVENTO["C1"] if previa else revision.MOTIVO_OTRO_EVENTO
                    almacen.no_confirmar(con, f["id"], motivo, SIMULACION)
                n += 1
            for id_ev in faltan:                                             # eventos que el sistema no propuso
                agregado = almacen.agregar_identificado(con, id_epicrisis, id_ev, SIMULACION)
                almacen.confirmar(con, agregado, id_ev, "Hospitalización", servicio, hoy, SIMULACION)
                n += 1
        almacen.registrar(con, "practica_simulada", None, f"decisiones={n}")
    return n
