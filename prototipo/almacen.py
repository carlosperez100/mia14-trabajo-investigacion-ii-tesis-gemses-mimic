# -*- coding: utf-8 -*-
"""
ALMACÉN LOCAL (SQLite) del prototipo: epicrisis, detecciones, eventos identificados y su validación, eventos
confirmados, cierres de caso, impactos valorados por el usuario, planes de acción con sus actividades y bitácora.

La base vive en la carpeta local del prototipo (fuera del repositorio). La bitácora registra quién hizo qué y cuándo,
con identificadores y conteos, pero nunca el texto de una epicrisis ni las citas.
"""
import json
from types import SimpleNamespace
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

from .rutas import ruta_base

ESQUEMA = """
CREATE TABLE IF NOT EXISTS epicrisis (
    id_epicrisis TEXT PRIMARY KEY,
    texto        TEXT NOT NULL,
    variables    TEXT NOT NULL,
    codigos_cie  TEXT NOT NULL,
    version_cie  INTEGER NOT NULL,
    origen       TEXT NOT NULL,
    creado       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS detecciones (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    id_epicrisis     TEXT NOT NULL REFERENCES epicrisis(id_epicrisis) ON DELETE CASCADE,
    probabilidad     REAL NOT NULL,
    marca            INTEGER NOT NULL,
    sin_codigo       INTEGER NOT NULL,
    cola             TEXT NOT NULL,
    codigos_evento   TEXT NOT NULL,
    corte            REAL NOT NULL,
    modelo_sha256    TEXT NOT NULL,
    modelo_tipo      TEXT NOT NULL,
    version_contrato TEXT NOT NULL,
    fecha_hora       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eventos (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    id_epicrisis   TEXT REFERENCES epicrisis(id_epicrisis) ON DELETE CASCADE,
    id_ev          INTEGER NOT NULL,
    proceso        TEXT NOT NULL,
    servicio       TEXT NOT NULL,
    fecha          TEXT NOT NULL,
    cita_ancla     TEXT,
    gravedad       TEXT,
    nexo           TEXT,
    via            TEXT,
    ersp           TEXT,
    criterio_ec    TEXT,
    cita_desenlace TEXT,
    dudoso         INTEGER NOT NULL DEFAULT 0,
    motivo_dudoso  TEXT,
    confianza      TEXT,
    nota           TEXT,
    estado         TEXT NOT NULL,
    revisor        TEXT NOT NULL,
    origen         TEXT NOT NULL,
    creado         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cierres (
    id_epicrisis TEXT PRIMARY KEY REFERENCES epicrisis(id_epicrisis) ON DELETE CASCADE,
    resultado    TEXT NOT NULL,
    revisor      TEXT NOT NULL,
    fecha        TEXT NOT NULL,
    motivo       TEXT
);
CREATE TABLE IF NOT EXISTS impactos_usuario (
    id_ev INTEGER PRIMARY KEY,
    C INTEGER NOT NULL, D INTEGER NOT NULL, E INTEGER NOT NULL, F INTEGER NOT NULL,
    fecha TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS identificados (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    id_epicrisis   TEXT NOT NULL REFERENCES epicrisis(id_epicrisis) ON DELETE CASCADE,
    id_ev          INTEGER,
    probabilidad   REAL,
    fuente         TEXT NOT NULL,
    estado         TEXT NOT NULL DEFAULT 'pendiente',
    id_ev_final    INTEGER,
    motivo         TEXT,
    nota           TEXT,
    proceso        TEXT,
    servicio       TEXT,
    fecha_evento   TEXT,
    revisor        TEXT,
    fecha_decision TEXT,
    id_evento      INTEGER,
    creado         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS planes (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    id_ev              INTEGER NOT NULL,
    proceso            TEXT NOT NULL,
    servicio           TEXT,
    nivel              TEXT NOT NULL,
    responsable        TEXT,
    comite             TEXT,
    fecha_corte        TEXT NOT NULL,
    fecha_plan         TEXT NOT NULL,
    limite_plan        TEXT NOT NULL,
    limite_ejecucion   TEXT NOT NULL,
    objetivo           TEXT,
    indicador          TEXT,
    basal              TEXT,
    meta               TEXT,
    estado             TEXT NOT NULL DEFAULT 'en_ejecucion',
    fecha_cierre       TEXT,
    sustento           TEXT,
    revisor            TEXT NOT NULL,
    origen             TEXT NOT NULL,
    creado             TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS actividades (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    id_plan  INTEGER NOT NULL REFERENCES planes(id) ON DELETE CASCADE,
    que      TEXT NOT NULL,
    como     TEXT,
    quien    TEXT NOT NULL,
    inicio   TEXT,
    fin      TEXT NOT NULL,
    donde    TEXT,
    porque   TEXT,
    costo    REAL,
    avance   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS versiones_modelo (
    version        INTEGER PRIMARY KEY,
    estado         TEXT NOT NULL,
    archivo        TEXT NOT NULL,
    sha256         TEXT NOT NULL,
    sha256_anexo02 TEXT NOT NULL,
    origen         INTEGER NOT NULL,
    n_decisiones   INTEGER NOT NULL,
    n_nuevas       INTEGER NOT NULL,
    n_simuladas    INTEGER NOT NULL,
    n_usuarios     INTEGER NOT NULL,
    comparacion    TEXT NOT NULL,
    entreno        TEXT NOT NULL,
    fecha          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ejemplos_version (
    version      INTEGER NOT NULL REFERENCES versiones_modelo(version) ON DELETE CASCADE,
    huella       TEXT NOT NULL,
    id_epicrisis TEXT NOT NULL,
    texto        TEXT NOT NULL,
    variables    TEXT NOT NULL,
    y            INTEGER NOT NULL,
    id_ev        TEXT NOT NULL,
    simulada     INTEGER NOT NULL,
    origen       TEXT NOT NULL,
    PRIMARY KEY (version, huella)
);
CREATE TABLE IF NOT EXISTS decisiones_version (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha       TEXT NOT NULL,
    version     INTEGER NOT NULL,
    accion      TEXT NOT NULL,
    responsable TEXT NOT NULL,
    nota        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bitacora (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha        TEXT NOT NULL,
    accion       TEXT NOT NULL,
    id_epicrisis TEXT,
    detalle      TEXT
);
"""


# Origen de las historias inventadas de práctica (prototipo/practica.py). Enseñan al modelo y no cuentan en Inicio, en el
# tablero ni en la Matriz: las consultas las dejan fuera, salvo que se pidan.
PRACTICA = "practica"
ESPERA = 30                     # segundos que una acción espera a que termine la de otra persona


def _ahora():
    return datetime.now().isoformat(timespec="seconds")


class BaseOcupada(Exception):
    """Otra conexión no soltó la base en el tiempo de espera (ESPERA)."""


@contextmanager
def conexion(ruta=None):
    """Una acción sobre la base: se guarda entera o, si algo falla, no se guarda nada."""
    con = sqlite3.connect(ruta or ruta_base(), timeout=ESPERA)
    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA secure_delete = ON")        # lo borrado se sobrescribe con ceros en el archivo de la base
        habia_identificados = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'identificados'").fetchone()
        con.executescript(ESQUEMA)
        if "motivo" not in {f["name"] for f in con.execute("PRAGMA table_info(cierres)")}:   # bases creadas antes del motivo
            con.execute("ALTER TABLE cierres ADD COLUMN motivo TEXT")
        if "eventos_anexo02" not in {f["name"] for f in con.execute("PRAGMA table_info(detecciones)")}:   # contrato 1.0
            con.execute("ALTER TABLE detecciones ADD COLUMN eventos_anexo02 TEXT NOT NULL DEFAULT '[]'")
        if not habia_identificados:
            _migrar_identificados(con)
        yield con
        con.commit()
    except (sqlite3.OperationalError, pd.errors.DatabaseError) as e:       # pandas envuelve el error de sqlite3
        if "locked" not in str(e):
            raise
        raise BaseOcupada("Otra persona está usando la base y no se cambió nada. Conviene intentarlo de nuevo.") from e
    finally:
        con.close()


def compactar():
    """Reescribe el archivo de la base sin el espacio libre, donde podía quedar texto borrado por versiones anteriores."""
    con = sqlite3.connect(ruta_base(), timeout=ESPERA)
    try:
        con.execute("VACUUM")
    except sqlite3.OperationalError as e:
        if "locked" not in str(e):
            raise
        raise BaseOcupada("Se borró lo pedido, pero otra persona estaba usando la base y no se pudo reescribir el archivo. Conviene "
                          "borrar otra vez.") from e
    finally:
        con.close()


def turno(con):
    """Reserva la escritura antes de leer. Si dos personas actúan a la vez, la segunda espera y decide con lo que dejó la
    primera, no con lo que había antes."""
    if not con.in_transaction:
        con.execute("BEGIN IMMEDIATE")


def registrar(con, accion, id_epicrisis=None, detalle=None):
    """Bitácora: acción, identificador y un detalle corto sin texto clínico."""
    con.execute("INSERT INTO bitacora (fecha, accion, id_epicrisis, detalle) VALUES (?, ?, ?, ?)",
                (_ahora(), accion, id_epicrisis, detalle))


# ---------------------------------------------------------------- epicrisis y detecciones
def existe(con, id_epicrisis):
    return con.execute("SELECT 1 FROM epicrisis WHERE id_epicrisis = ?", (id_epicrisis,)).fetchone() is not None


def guardar_epicrisis(con, ep, origen, reemplazar=False):
    """Guarda la epicrisis. Si ya existe y se pide reemplazarla, se borran en cascada sus detecciones, sus eventos y su
    cierre, y la bitácora registra cuántos eventos y cierres se borraron (sin texto)."""
    if existe(con, ep.id_epicrisis):
        if not reemplazar:
            raise ValueError(f"Ya existe una epicrisis con el identificador {ep.id_epicrisis}.")
        n_ev = con.execute("SELECT COUNT(*) FROM eventos WHERE id_epicrisis = ?", (ep.id_epicrisis,)).fetchone()[0]
        n_c = con.execute("SELECT COUNT(*) FROM cierres WHERE id_epicrisis = ?", (ep.id_epicrisis,)).fetchone()[0]
        con.execute("DELETE FROM epicrisis WHERE id_epicrisis = ?", (ep.id_epicrisis,))
        registrar(con, "epicrisis_reemplazada", ep.id_epicrisis, f"eventos_borrados={n_ev}; cierres_borrados={n_c}")
    con.execute("INSERT INTO epicrisis VALUES (?, ?, ?, ?, ?, ?, ?)",
                (ep.id_epicrisis, ep.texto, json.dumps(ep.variables, default=str), json.dumps(ep.codigos_cie),
                 int(ep.version_cie), origen, _ahora()))


def guardar_deteccion(con, d):
    """Guarda la detección y crea los eventos identificados que pasan a validación (ver identificar())."""
    con.execute("""INSERT INTO detecciones (id_epicrisis, probabilidad, marca, sin_codigo, cola, codigos_evento, corte,
                   modelo_sha256, modelo_tipo, version_contrato, fecha_hora, eventos_anexo02)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (d.id_epicrisis, d.probabilidad, int(d.marca), int(d.sin_codigo), d.cola,
                 json.dumps(d.codigos_evento, ensure_ascii=False), d.corte, d.modelo_sha256, d.modelo_tipo,
                 d.version_contrato, d.fecha_hora, json.dumps(getattr(d, "eventos_anexo02", []))))
    registrar(con, "deteccion", d.id_epicrisis, f"p={d.probabilidad:.4f}; cola={d.cola}; modelo={d.modelo_sha256[:12]}")
    identificar(con, d)


def identificar(con, d):
    """Eventos identificados de una historia: cada Id. de Evento que propone el modelo del texto (fuente “texto”) y cada
    Id. que sugiere un código CIE de evento (fuente “cie”), sin repetir. Una historia marcada sin ninguna propuesta
    entra con el Id. vacío, para que quien valida lo tipifique o lo descarte. Reemplaza los pendientes anteriores de esa
    historia; las decisiones ya tomadas se conservan."""
    con.execute("DELETE FROM identificados WHERE id_epicrisis = ? AND estado = 'pendiente'", (d.id_epicrisis,))
    decididos = {r[0] for r in con.execute("SELECT id_ev FROM identificados WHERE id_epicrisis = ?", (d.id_epicrisis,))}
    filas = [(int(e["id_ev"]), float(e["probabilidad"]), "texto") for e in getattr(d, "eventos_anexo02", [])]
    for c in d.codigos_evento:
        if c.get("es_evento") and c.get("id_ev_sugerido") is not None:
            filas.append((int(c["id_ev_sugerido"]), None, "cie"))
    vistos = set(decididos)
    nuevos = 0
    for id_ev, prob, fuente in filas:
        if id_ev in vistos:
            continue
        vistos.add(id_ev)
        con.execute("INSERT INTO identificados (id_epicrisis, id_ev, probabilidad, fuente, creado) VALUES (?, ?, ?, ?, ?)",
                    (d.id_epicrisis, id_ev, prob, fuente, _ahora()))
        nuevos += 1
    if d.marca and not filas and not decididos:
        con.execute("INSERT INTO identificados (id_epicrisis, id_ev, probabilidad, fuente, creado) VALUES (?, NULL, ?, 'texto', ?)",
                    (d.id_epicrisis, d.probabilidad, _ahora()))
        nuevos += 1
    if nuevos:
        registrar(con, "eventos_identificados", d.id_epicrisis, f"n={nuevos}")


def _migrar_identificados(con):
    """Bases del contrato 1.0: las detecciones guardadas antes de que existiera la validación pasan a “2 · Validar” con
    lo que traían (códigos CIE de evento y marca), una sola vez, al crear la tabla de identificados."""
    filas = con.execute("""SELECT d.* FROM detecciones d JOIN (SELECT id_epicrisis, MAX(id) AS id FROM detecciones
                           GROUP BY id_epicrisis) u ON u.id = d.id""").fetchall()
    for f in filas:
        d = SimpleNamespace(id_epicrisis=f["id_epicrisis"], marca=bool(f["marca"]), probabilidad=f["probabilidad"],
                            codigos_evento=json.loads(f["codigos_evento"] or "[]"),
                            eventos_anexo02=json.loads(f["eventos_anexo02"] or "[]"))
        identificar(con, d)
    if filas:
        registrar(con, "migracion_identificados", None, f"detecciones={len(filas)}")


def origen_de(con, id_epicrisis):
    f = con.execute("SELECT origen FROM epicrisis WHERE id_epicrisis = ?", (id_epicrisis,)).fetchone()
    return f["origen"] if f else None


def guardar_lote(con, epicrisis, detecciones, origen, reemplazar=False, accion="lote_procesado", solo_origen=None):
    """Guarda cada epicrisis válida con su detección. Devuelve los identificadores omitidos porque ya existían. Con
    solo_origen, solo se reemplazan las que ya existían con ese origen; las de otro origen se omiten, para que una carga de
    demostración no borre lo que cargó un usuario con el mismo identificador."""
    turno(con)
    por_id = {e.id_epicrisis: e for e in epicrisis}
    omitidas = []
    for d in detecciones:
        previo = origen_de(con, d.id_epicrisis)
        if previo is not None and (not reemplazar or (solo_origen is not None and previo != solo_origen)):
            omitidas.append(d.id_epicrisis)
            continue
        guardar_epicrisis(con, por_id[d.id_epicrisis], origen, reemplazar=True)
        guardar_deteccion(con, d)
    registrar(con, accion, None, f"filas={len(epicrisis)}; validas={len(detecciones)}; omitidas={len(omitidas)}")
    return omitidas


def detecciones(con, practica=False):
    """Última detección de cada epicrisis, con su estado de revisión (sin el texto). Las de práctica, solo si se piden."""
    q = f"""SELECT d.*, e.origen, c.resultado AS cierre, c.motivo AS motivo_cierre,
                  (SELECT COUNT(*) FROM eventos v WHERE v.id_epicrisis = d.id_epicrisis AND v.estado != 'descartado') AS n_eventos
           FROM detecciones d JOIN epicrisis e USING (id_epicrisis)
           LEFT JOIN cierres c USING (id_epicrisis)
           WHERE d.id = (SELECT MAX(id) FROM detecciones x WHERE x.id_epicrisis = d.id_epicrisis)
                 {"" if practica else f"AND e.origen != '{PRACTICA}'"}
           ORDER BY d.probabilidad DESC"""
    t = pd.read_sql_query(q, con)
    t["codigos_evento"] = t.codigos_evento.map(json.loads)
    t["eventos_anexo02"] = t.eventos_anexo02.map(json.loads)
    return t


def epicrisis(con, id_epicrisis):
    f = con.execute("SELECT * FROM epicrisis WHERE id_epicrisis = ?", (id_epicrisis,)).fetchone()
    if f is None:
        return None
    d = dict(f)
    d["variables"], d["codigos_cie"] = json.loads(d["variables"]), json.loads(d["codigos_cie"])
    return d


# ---------------------------------------------------------------- eventos y cierres
CAMPOS_EVENTO = ["id_epicrisis", "id_ev", "proceso", "servicio", "fecha", "cita_ancla", "gravedad", "nexo", "via", "ersp",
                 "criterio_ec", "cita_desenlace", "dudoso", "motivo_dudoso", "confianza", "nota", "estado", "revisor", "origen"]


def guardar_evento(con, ev):
    fila = {k: ev.get(k) for k in CAMPOS_EVENTO}
    fila["dudoso"] = int(bool(fila["dudoso"]))
    fila["estado"] = fila["estado"] or ("dudoso" if fila["dudoso"] else "confirmado")
    cur = con.execute(f"INSERT INTO eventos ({', '.join(CAMPOS_EVENTO)}, creado) VALUES ({', '.join('?' * len(CAMPOS_EVENTO))}, ?)",
                      [fila[k] for k in CAMPOS_EVENTO] + [_ahora()])
    registrar(con, "evento_registrado", fila["id_epicrisis"],
              f"evento={cur.lastrowid}; id_ev={fila['id_ev']}; estado={fila['estado']}; revisor={fila['revisor']}")
    return cur.lastrowid


def eventos(con, estados=("confirmado",), id_epicrisis=None):
    q = f"SELECT * FROM eventos WHERE estado IN ({', '.join('?' * len(estados))})"
    p = list(estados)
    if id_epicrisis:
        q += " AND id_epicrisis = ?"
        p.append(id_epicrisis)
    return pd.read_sql_query(q + " ORDER BY fecha, id", con, params=p)


def cambiar_estado(con, id_evento, estado, revisor):
    con.execute("UPDATE eventos SET estado = ? WHERE id = ?", (estado, int(id_evento)))
    f = con.execute("SELECT id_epicrisis FROM eventos WHERE id = ?", (int(id_evento),)).fetchone()
    registrar(con, f"evento_{estado}", f["id_epicrisis"] if f else None, f"evento={id_evento}; revisor={revisor}")


def cerrar(con, id_epicrisis, resultado, revisor, motivo=None):
    """Cierra el caso. El cierre sin eventos lleva su motivo (revision.MOTIVOS_SIN_EVENTO), que queda en la bitácora."""
    con.execute("INSERT OR REPLACE INTO cierres (id_epicrisis, resultado, revisor, fecha, motivo) VALUES (?, ?, ?, ?, ?)",
                (id_epicrisis, resultado, revisor, _ahora(), motivo))
    registrar(con, "caso_cerrado", id_epicrisis, f"resultado={resultado}; " + (f"motivo={motivo}; " if motivo else "")
              + f"revisor={revisor}")


def reabrir(con, id_epicrisis, revisor):
    con.execute("DELETE FROM cierres WHERE id_epicrisis = ?", (id_epicrisis,))
    registrar(con, "caso_reabierto", id_epicrisis, f"revisor={revisor}")


# ---------------------------------------------------------------- validación de los eventos identificados
ESTADOS_IDENTIFICADO = {"pendiente": "Pendiente", "confirmado": "Confirmado", "no_confirmado": "No confirmado"}
FUENTES = {"texto": "Texto de la historia", "cie": "Código CIE del alta", "revisor": "Agregado por quien valida",
           "muestra": "Muestra al azar de las no marcadas"}


def identificados(con, estados=None, practica=False):
    """Eventos identificados con el origen y la probabilidad de detección de su historia (sin texto). Los de las historias de
    práctica, solo si se piden."""
    q = """SELECT i.*, e.origen,
                  (SELECT d.probabilidad FROM detecciones d WHERE d.id_epicrisis = i.id_epicrisis ORDER BY d.id DESC LIMIT 1)
                      AS prob_deteccion
           FROM identificados i JOIN epicrisis e USING (id_epicrisis)"""
    p = list(estados or [])
    filtros = ([f"i.estado IN ({', '.join('?' * len(p))})"] if p else []) + ([] if practica else [f"e.origen != '{PRACTICA}'"])
    if filtros:
        q += " WHERE " + " AND ".join(filtros)
    return pd.read_sql_query(q + " ORDER BY i.estado != 'pendiente', prob_deteccion DESC, i.id", con, params=p)


def _quitar_evento_de(con, id_identificado):
    f = con.execute("SELECT id_evento FROM identificados WHERE id = ?", (int(id_identificado),)).fetchone()
    if f and f["id_evento"]:
        con.execute("DELETE FROM eventos WHERE id = ?", (int(f["id_evento"]),))


def confirmar(con, id_identificado, id_ev, proceso, servicio, fecha_evento, revisor, nota=None):
    """Confirma el evento: queda como ERSP confirmado (tabla eventos, origen “validacion”) y entra a la Matriz. En una
    historia de práctica solo se guarda la decisión: no crea un ERSP. Devuelve el ERSP creado, o None."""
    turno(con)
    f = con.execute("SELECT * FROM identificados WHERE id = ?", (int(id_identificado),)).fetchone()
    if f is None:
        raise ValueError("No existe ese evento identificado.")
    if not proceso or not str(servicio or "").strip() or not fecha_evento or id_ev is None:
        raise ValueError("Para confirmar se indican el Id. de Evento, el proceso, el servicio y la fecha del evento.")
    _quitar_evento_de(con, id_identificado)
    id_evento = None
    if origen_de(con, f["id_epicrisis"]) != PRACTICA:
        id_evento = guardar_evento(con, {"id_epicrisis": f["id_epicrisis"], "id_ev": int(id_ev), "proceso": proceso,
                                         "servicio": str(servicio).strip(), "fecha": str(fecha_evento), "ersp": "EA",
                                         "nota": nota or None, "estado": "confirmado", "revisor": revisor,
                                         "origen": "validacion"})
    con.execute("""UPDATE identificados SET estado = 'confirmado', id_ev_final = ?, motivo = NULL, nota = ?, proceso = ?,
                   servicio = ?, fecha_evento = ?, revisor = ?, fecha_decision = ?, id_evento = ? WHERE id = ?""",
                (int(id_ev), nota or None, proceso, str(servicio).strip(), str(fecha_evento), revisor, _ahora(), id_evento,
                 int(id_identificado)))
    registrar(con, "evento_confirmado", f["id_epicrisis"],
              f"identificado={id_identificado}; propuesto={f['id_ev']}; final={id_ev}; revisor={revisor}")
    return id_evento


def no_confirmar(con, id_identificado, motivo, revisor, nota=None):
    """No confirma el evento. El motivo es obligatorio y queda en la bitácora."""
    if not str(motivo or "").strip():
        raise ValueError("Para no confirmar el evento se indica el motivo.")
    if motivo == "Otro" and not str(nota or "").strip():
        raise ValueError("Con el motivo “Otro” se escribe la razón en la nota.")
    turno(con)
    f = con.execute("SELECT id_epicrisis, id_ev FROM identificados WHERE id = ?", (int(id_identificado),)).fetchone()
    if f is None:
        raise ValueError("No existe ese evento identificado.")
    _quitar_evento_de(con, id_identificado)
    con.execute("""UPDATE identificados SET estado = 'no_confirmado', id_ev_final = NULL, motivo = ?, nota = ?, proceso = NULL,
                   servicio = NULL, fecha_evento = NULL, revisor = ?, fecha_decision = ?, id_evento = NULL WHERE id = ?""",
                (motivo, nota or None, revisor, _ahora(), int(id_identificado)))
    registrar(con, "evento_no_confirmado", f["id_epicrisis"],
              f"identificado={id_identificado}; propuesto={f['id_ev']}; motivo={motivo}; revisor={revisor}")


def volver_a_pendiente(con, id_identificado, revisor):
    turno(con)
    f = con.execute("SELECT id_epicrisis FROM identificados WHERE id = ?", (int(id_identificado),)).fetchone()
    _quitar_evento_de(con, id_identificado)
    con.execute("""UPDATE identificados SET estado = 'pendiente', id_ev_final = NULL, motivo = NULL, nota = NULL,
                   proceso = NULL, servicio = NULL, fecha_evento = NULL, revisor = NULL, fecha_decision = NULL,
                   id_evento = NULL WHERE id = ?""", (int(id_identificado),))
    registrar(con, "validacion_reabierta", f["id_epicrisis"] if f else None, f"identificado={id_identificado}; revisor={revisor}")


def agregar_identificado(con, id_epicrisis, id_ev, revisor):
    """Evento que el sistema no identificó y que agrega quien valida; queda pendiente de su decisión."""
    if not existe(con, id_epicrisis):
        raise ValueError("No existe esa historia clínica.")
    cur = con.execute("INSERT INTO identificados (id_epicrisis, id_ev, probabilidad, fuente, creado) VALUES (?, ?, NULL, 'revisor', ?)",
                      (id_epicrisis, int(id_ev), _ahora()))
    registrar(con, "evento_agregado", id_epicrisis, f"identificado={cur.lastrowid}; id_ev={id_ev}; revisor={revisor}")
    return cur.lastrowid


# ---------------------------------------------------------------- planes de acción (Anexo N.° 04) y sus actividades
CAMPOS_PLAN = ["id_ev", "proceso", "servicio", "nivel", "responsable", "comite", "fecha_corte", "fecha_plan", "limite_plan",
               "limite_ejecucion", "objetivo", "indicador", "basal", "meta", "revisor", "origen"]
CAMPOS_ACTIVIDAD = ["que", "como", "quien", "inicio", "fin", "donde", "porque", "costo", "avance"]


def _validar_actividad(a):
    if not str(a.get("que") or "").strip() or not str(a.get("quien") or "").strip() or not a.get("fin"):
        raise ValueError("Cada actividad lleva qué se hará, quién la hará y cuándo termina.")


def guardar_plan(con, plan, actividades=()):
    for a in actividades:                     # se valida todo antes de escribir, para no dejar un plan a medias
        _validar_actividad(a)
    fila = {k: plan.get(k) for k in CAMPOS_PLAN}
    fila["origen"] = fila["origen"] or "usuario"
    cur = con.execute(f"INSERT INTO planes ({', '.join(CAMPOS_PLAN)}, creado) VALUES ({', '.join('?' * len(CAMPOS_PLAN))}, ?)",
                      [fila[k] for k in CAMPOS_PLAN] + [_ahora()])
    for a in actividades:
        guardar_actividad(con, cur.lastrowid, a, registrar_accion=False)
    registrar(con, "plan_registrado", None, f"plan={cur.lastrowid}; id_ev={fila['id_ev']}; proceso={fila['proceso']}; "
                                            f"nivel={fila['nivel']}; actividades={len(actividades)}; revisor={fila['revisor']}")
    return cur.lastrowid


def guardar_actividad(con, id_plan, a, registrar_accion=True):
    _validar_actividad(a)
    fila = {k: a.get(k) for k in CAMPOS_ACTIVIDAD}
    fila["avance"] = int(fila["avance"] or 0)
    cur = con.execute(f"INSERT INTO actividades (id_plan, {', '.join(CAMPOS_ACTIVIDAD)}) VALUES (?, {', '.join('?' * len(CAMPOS_ACTIVIDAD))})",
                      [int(id_plan)] + [fila[k] for k in CAMPOS_ACTIVIDAD])
    if registrar_accion:
        registrar(con, "actividad_registrada", None, f"plan={id_plan}; actividad={cur.lastrowid}")
    return cur.lastrowid


def avance_actividad(con, id_actividad, avance, revisor):
    avance = max(0, min(100, int(avance)))
    con.execute("UPDATE actividades SET avance = ? WHERE id = ?", (avance, int(id_actividad)))
    registrar(con, "actividad_avance", None, f"actividad={id_actividad}; avance={avance}; revisor={revisor}")


def cerrar_plan(con, id_plan, fecha_cierre, sustento, revisor):
    """num. 21.8: concluido el plazo, el comité verifica la ejecución, adjunta el sustento y el grupo figura “Gestionado”."""
    if not str(sustento or "").strip():
        raise ValueError("Para dar por concluida la gestión se registra el sustento de la verificación (num. 21.8).")
    con.execute("UPDATE planes SET estado = 'gestionado', fecha_cierre = ?, sustento = ? WHERE id = ?",
                (str(fecha_cierre), sustento.strip(), int(id_plan)))
    registrar(con, "plan_gestionado", None, f"plan={id_plan}; cierre={fecha_cierre}; revisor={revisor}")


def reabrir_plan(con, id_plan, revisor):
    con.execute("UPDATE planes SET estado = 'en_ejecucion', fecha_cierre = NULL, sustento = NULL WHERE id = ?", (int(id_plan),))
    registrar(con, "plan_reabierto", None, f"plan={id_plan}; revisor={revisor}")


def planes(con):
    q = """SELECT p.*, (SELECT COUNT(*) FROM actividades a WHERE a.id_plan = p.id) AS n_actividades,
                  (SELECT ROUND(AVG(a.avance), 0) FROM actividades a WHERE a.id_plan = p.id) AS avance
           FROM planes p ORDER BY p.estado = 'gestionado', p.limite_ejecucion, p.id"""
    return pd.read_sql_query(q, con)


def actividades(con, id_plan):
    return pd.read_sql_query("SELECT * FROM actividades WHERE id_plan = ? ORDER BY fin, id", con, params=(int(id_plan),))


def cargar_historial_demo(con, eventos_demo, planes_demo):
    """Historial inventado de la demostración: ERSP confirmados de varios meses y planes de acción con sus actividades.
    Reemplaza el historial y los planes de demostración cargados antes."""
    previos = con.execute("DELETE FROM eventos WHERE origen = 'demo' AND id_epicrisis IS NULL").rowcount
    con.execute("DELETE FROM planes WHERE origen = 'demo'")
    for f in eventos_demo.itertuples(index=False):
        con.execute(f"INSERT INTO eventos ({', '.join(CAMPOS_EVENTO)}, creado) VALUES ({', '.join('?' * len(CAMPOS_EVENTO))}, ?)",
                    [None, int(f.id_ev), f.proceso, f.servicio, pd.Timestamp(f.fecha).date().isoformat(), None, None, None,
                     None, "EA", None, None, 0, None, None, "ERSP inventado para la demostración", "confirmado",
                     "demostración", "demo", _ahora()])
    for plan, acts in planes_demo:
        id_plan = guardar_plan(con, plan | {"origen": "demo", "revisor": "demostración"}, acts)
        if plan.get("estado") == "gestionado":
            con.execute("UPDATE planes SET estado = 'gestionado', fecha_cierre = ?, sustento = ? WHERE id = ?",
                        (plan["fecha_cierre"], plan["sustento"], id_plan))
    registrar(con, "demo_historial_cargado", None, f"ersp={len(eventos_demo)}; planes={len(planes_demo)}; reemplazados={previos}")


# ---------------------------------------------------------------- impactos valorados por el usuario
def impactos_usuario(con):
    t = pd.read_sql_query("SELECT id_ev, C, D, E, F FROM impactos_usuario", con)
    return t.set_index("id_ev") if len(t) else None


def guardar_impacto(con, id_ev, c, d, e, f):
    con.execute("INSERT OR REPLACE INTO impactos_usuario VALUES (?, ?, ?, ?, ?, ?)",
                (int(id_ev), int(c), int(d), int(e), int(f), _ahora()))
    registrar(con, "impacto_valorado", None, f"id_ev={id_ev}; C={c}; D={d}; E={e}; F={f}")


# ---------------------------------------------------------------- bitácora y demostración
def bitacora(con, limite=200):
    return pd.read_sql_query("SELECT fecha, accion, id_epicrisis, detalle FROM bitacora ORDER BY id DESC LIMIT ?",
                             con, params=(limite,))


def cargar_ersp_demo(con, tabla):
    """ERSP inventados para la Matriz (sin epicrisis asociada). Reemplaza los que se hayan cargado antes, para no
    duplicar la frecuencia A."""
    previos = con.execute("DELETE FROM eventos WHERE origen = 'demo' AND id_epicrisis IS NULL").rowcount
    for f in tabla.itertuples(index=False):
        con.execute(f"INSERT INTO eventos ({', '.join(CAMPOS_EVENTO)}, creado) VALUES ({', '.join('?' * len(CAMPOS_EVENTO))}, ?)",
                    [None, int(f.id_ev), f.proceso, f.servicio, pd.Timestamp(f.fecha).date().isoformat(), None, None, None,
                     None, "EA", None, None, 0, None, None, "ERSP inventado para la demostración", "confirmado",
                     "demostración", "demo", _ahora()])
    registrar(con, "demo_ersp_cargados", None, f"n={len(tabla)}; reemplazados={previos}")


def borrar_todo(con):
    """Servidor de demostración: borra todas las epicrisis, detecciones, eventos y cierres, también los que pegó o
    subió un usuario, y las versiones que aprendieron de ellos. La bitácora, que no guarda texto, y las valoraciones de
    impacto se conservan. Los archivos de las versiones los borra aprendizaje.reiniciar()."""
    n_e = con.execute("SELECT COUNT(*) FROM epicrisis").fetchone()[0]
    n_v = con.execute("SELECT COUNT(*) FROM eventos").fetchone()[0]
    for tabla in ("actividades", "planes", "identificados", "cierres", "eventos", "detecciones", "epicrisis",
                  "ejemplos_version", "versiones_modelo", "decisiones_version"):
        con.execute(f"DELETE FROM {tabla}")
    registrar(con, "servidor_borrado_total", None, f"epicrisis={n_e}; eventos={n_v}")
    return n_e, n_v


def borrar_demo(con):
    n_e = con.execute("SELECT COUNT(*) FROM epicrisis WHERE origen IN ('demo', ?)", (PRACTICA,)).fetchone()[0]
    n_v = con.execute("SELECT COUNT(*) FROM eventos WHERE origen = 'demo'").fetchone()[0]
    con.execute("DELETE FROM eventos WHERE origen = 'demo'")
    con.execute("DELETE FROM planes WHERE origen = 'demo'")
    con.execute("DELETE FROM eventos WHERE id_epicrisis IN (SELECT id_epicrisis FROM epicrisis WHERE origen = 'demo')")
    con.execute("DELETE FROM epicrisis WHERE origen IN ('demo', ?)", (PRACTICA,))
    registrar(con, "demo_borrada", None, f"epicrisis={n_e}; ersp={n_v}")
    return n_e, n_v
