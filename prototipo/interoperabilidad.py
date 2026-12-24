# -*- coding: utf-8 -*-
"""
INTEROPERABILIDAD: entrada de historias clínicas desde HL7 FHIR R4 o desde una base de datos, y salida de los eventos
confirmados como recursos FHIR AdverseEvent.

Entrada FHIR R4. Un Bundle (JSON) con estos recursos, enlazados por sus referencias:
  Encounter          una hospitalización = una historia clínica (id_epicrisis = Encounter.id). De él salen la estancia
                     (period), el tipo de ingreso (priority o class), la procedencia (hospitalization.admitSource), el
                     destino al alta (hospitalization.dischargeDisposition) y el servicio (serviceType).
  Patient            sexo (gender) y edad a la fecha de ingreso (birthDate).
  Condition          diagnósticos codificados con la CIE: sistemas http://hl7.org/fhir/sid/icd-10, icd-10-cm (versión
                     10) e icd-9-cm (versión 9), enlazados por Condition.encounter.
  DocumentReference  el texto de la epicrisis (content.attachment, en texto plano o en base64), preferentemente el de
  o Composition      tipo LOINC 18842-5 (resumen de alta), enlazado por context.encounter o Composition.encounter.
  MedicationRequest  se cuentan los medicamentos distintos por hospitalización.
Las variables que el Bundle no trae quedan vacías y el modelo las imputa como en su entrenamiento.

Entrada desde una base de datos. Una consulta SELECT cuyas columnas tengan los nombres del contrato (id_epicrisis,
texto, las variables, codigos_cie, version_cie), renombradas con AS si hace falta. SQLite se abre con la biblioteca
estándar y en solo lectura; otros motores (PostgreSQL, SQL Server, Oracle, MySQL) con SQLAlchemy y el controlador de
cada motor instalado. En el servidor de demostración solo se consulta la base inventada de demostración.

Salida FHIR R4: un Bundle de tipo collection con un AdverseEvent por evento confirmado (actuality = actual), el
Id. de Evento del Anexo N.° 02 como código de un sistema local, el Encounter de la historia y quien confirmó.
"""
import base64
import html
import json
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import contrato

SISTEMAS_CIE = {"http://hl7.org/fhir/sid/icd-10": 10, "http://hl7.org/fhir/sid/icd-10-cm": 10,
                "http://hl7.org/fhir/sid/icd-9-cm": 9}
LOINC = "http://loinc.org"
LOINC_RESUMEN_ALTA = "18842-5"
SISTEMA_ANEXO02 = "urn:local:essalud:directiva-7-ogcyh-essalud-2020:anexo-02"   # sistema local: no es un URI oficial

# Códigos de las tablas de HL7 que se traducen a las categorías del modelo de demostración; un código no listado pasa
# con su texto (display) y el detector avisa que el modelo no lo vio.
PRIORIDAD = {"EL": "PROGRAMADO", "EM": "EMERGENCIA", "UR": "URGENCIA"}                 # v3 ActPriority
CLASE = {"OBSENC": "OBSERVACIÓN", "EMER": "EMERGENCIA"}                                 # v3 ActCode
PROCEDENCIA = {"emd": "EMERGENCIA", "gp": "REFERENCIA MÉDICA", "mp": "REFERENCIA MÉDICA",
               "hosp-trans": "TRASLADO DE OTRO HOSPITAL", "outp": "CONSULTA EXTERNA"}    # admit-source
DESTINO = {"home": "DOMICILIO", "alt-home": "DOMICILIO", "snf": "CENTRO DE CUIDADOS PROLONGADOS",
           "long": "CENTRO DE CUIDADOS PROLONGADOS", "rehab": "REHABILITACIÓN"}          # discharge-disposition
SEXO = {"male": "Hombre", "female": "Mujer"}
SOLO_SELECT = re.compile(r"^\s*(select|with)\b", re.I)


class ErrorInteroperabilidad(Exception):
    pass


# ---------------------------------------------------------------- FHIR R4: entrada
def _ref_id(ref):
    """“Encounter/abc” → “abc”; “urn:uuid:abc” (referencias dentro del Bundle, como las de Synthea) → “abc”."""
    if not isinstance(ref, dict) or not ref.get("reference"):
        return None
    r = str(ref["reference"]).strip().rstrip("/")
    if r.lower().startswith("urn:uuid:"):
        return r[len("urn:uuid:"):]
    return r.split("/")[-1]


def _dict(v):
    """Un elemento FHIR que debería ser un objeto; si viene en otra forma (lista de R5, texto), el primero o vacío."""
    if isinstance(v, list):
        v = v[0] if v else {}
    return v if isinstance(v, dict) else {}


def _codigo(concepto, tabla):
    """Traduce el primer coding conocido de un CodeableConcept; si no lo conoce, devuelve su texto o display."""
    concepto = _dict(concepto)
    if not concepto:
        return None
    codings = [c for c in (concepto.get("coding") or []) if isinstance(c, dict)]
    for c in codings:
        if c.get("code") in tabla:
            return tabla[c["code"]]
    for c in codings:
        if c.get("display"):
            return str(c["display"]).upper()
    return str(concepto["text"]).upper() if concepto.get("text") else None


def _texto_documento(recurso):
    """Texto plano de un DocumentReference o de una Composition."""
    if recurso.get("resourceType") == "DocumentReference":
        for c in recurso.get("content", []) or []:
            a = c.get("attachment", {}) or {}
            if a.get("data") and str(a.get("contentType", "text/plain")).startswith("text/"):
                try:
                    return base64.b64decode(a["data"]).decode("utf-8")
                except (ValueError, UnicodeDecodeError):
                    continue
        return None
    partes = []
    for s in recurso.get("section", []) or []:
        div = (s.get("text") or {}).get("div")
        if div:
            plano = html.unescape(re.sub(r"<[^>]+>", " ", div))
            partes.append((f"{s['title']}: " if s.get("title") else "") + re.sub(r"\s+", " ", plano).strip())
    return "\n\n".join(partes) or None


def _es_resumen_alta(recurso):
    return any(c.get("system") == LOINC and c.get("code") == LOINC_RESUMEN_ALTA
               for c in ((recurso.get("type") or {}).get("coding") or []))


def _encuentro_de(recurso):
    if recurso.get("resourceType") == "DocumentReference":
        enc = (recurso.get("context") or {}).get("encounter") or []
        return _ref_id(enc[0]) if enc else None
    return _ref_id(recurso.get("encounter"))


def _fecha(v):
    """Fecha FHIR (date o dateTime, con o sin zona) → Timestamp sin zona; None si falta o no se entiende."""
    if not v:
        return None
    try:
        x = pd.Timestamp(v)
    except (ValueError, TypeError):
        return None
    if pd.isna(x):
        return None
    return x.tz_convert(None) if x.tzinfo else x


def leer_fhir(contenido):
    """Lee un Bundle FHIR R4 (texto o bytes JSON). Devuelve (epicrisis, informe): las historias del contrato y un
    resumen de lo leído, con las hospitalizaciones que no traen texto de epicrisis y por eso no se procesan."""
    try:
        return _leer_fhir(contenido)
    except ErrorInteroperabilidad:
        raise
    except (AttributeError, TypeError, KeyError, ValueError, IndexError) as e:
        raise ErrorInteroperabilidad(f"El Bundle no tiene la forma de FHIR R4 que se espera ({type(e).__name__}).") from None


def _leer_fhir(contenido):
    try:
        bundle = json.loads(contenido)
    except (ValueError, TypeError) as e:
        raise ErrorInteroperabilidad(f"El archivo no es un JSON válido: {e}") from None
    if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
        raise ErrorInteroperabilidad("Se espera un recurso FHIR de tipo Bundle.")
    recursos = [e.get("resource") for e in bundle.get("entry", []) or []
                if isinstance(e, dict) and isinstance(e.get("resource"), dict)]
    por_tipo = {}
    for r in recursos:
        por_tipo.setdefault(r.get("resourceType"), []).append(r)
    pacientes = {r.get("id"): r for r in por_tipo.get("Patient", [])}
    textos, resumen = {}, {}
    for r in por_tipo.get("DocumentReference", []) + por_tipo.get("Composition", []):
        enc = _encuentro_de(r)
        txt = _texto_documento(r)
        if enc and txt and (enc not in textos or (_es_resumen_alta(r) and not resumen.get(enc))):
            textos[enc], resumen[enc] = txt, _es_resumen_alta(r)
    cie = {}
    for r in por_tipo.get("Condition", []):
        enc = _ref_id(r.get("encounter"))
        for c in ((r.get("code") or {}).get("coding") or []):
            if c.get("system") in SISTEMAS_CIE and c.get("code") and enc:
                cie.setdefault(enc, []).append((str(c["code"]), SISTEMAS_CIE[c["system"]]))
    medicamentos = {}
    for r in por_tipo.get("MedicationRequest", []):
        enc = _ref_id(r.get("encounter"))
        med = r.get("medicationCodeableConcept") or {}
        clave = json.dumps(med.get("coding") or med.get("text") or _ref_id(r.get("medicationReference")), sort_keys=True)
        if enc:
            medicamentos.setdefault(enc, set()).add(clave)
    eps, sin_texto = [], []
    for e in por_tipo.get("Encounter", []):
        eid = str(e.get("id") or "")
        if eid not in textos:
            sin_texto.append(eid or "(sin id)")
            continue
        per = _dict(e.get("period"))
        ini, fin = _fecha(per.get("start")), _fecha(per.get("end"))
        pac = pacientes.get(_ref_id(e.get("subject")), {})
        nac = _fecha(pac.get("birthDate"))
        hosp = _dict(e.get("hospitalization"))
        servicio = None
        if e.get("serviceType"):
            servicio = _codigo(e["serviceType"], {})
        clase = _dict(e.get("class"))
        clase = _dict(clase.get("coding")) or clase            # R5: class es una lista de CodeableConcept
        tipo = _codigo(e.get("priority"), PRIORIDAD) if e.get("priority") else CLASE.get(clase.get("code"))
        edad = None
        if ini is not None and nac is not None:
            edad = ini.year - nac.year - ((ini.month, ini.day) < (nac.month, nac.day))   # años cumplidos al ingreso
        v = {"edad": edad if edad is not None and edad >= 0 else None,
             "sexo": SEXO.get(pac.get("gender")),
             "estancia_dias": round((fin - ini).total_seconds() / 86400, 1) if ini is not None and fin is not None else None,
             "tipo_ingreso": tipo, "procedencia": _codigo(hosp.get("admitSource"), PROCEDENCIA),
             "destino_alta": _codigo(hosp.get("dischargeDisposition"), DESTINO), "servicio": servicio,
             "servicio_alta": servicio, "n_medicamentos": len(medicamentos.get(eid, ())) or None}
        codigos = cie.get(eid, [])
        version = max((ver for _, ver in codigos), default=10)
        eps.append(contrato.Epicrisis(id_epicrisis=eid, texto=textos[eid],
                                      variables={k: x for k, x in v.items() if x is not None},
                                      codigos_cie=[c for c, ver in codigos if ver == version], version_cie=version))
    informe = {"recursos": len(recursos), "hospitalizaciones": len(por_tipo.get("Encounter", [])), "con_texto": len(eps),
               "sin_texto": sin_texto, "con_resumen_alta_loinc": sum(1 for x in eps if resumen.get(x.id_epicrisis)),
               "con_codigos_cie": sum(1 for x in eps if x.codigos_cie)}
    return eps, informe


# ---------------------------------------------------------------- FHIR R4: Bundle de ejemplo a partir de un CSV del contrato
def _concepto(sistema, codigo, texto):
    """CodeableConcept con el código de la tabla de HL7 y el valor local como display (el código “oth”/“other” solo no
    dice cuál es)."""
    c = {"coding": [{"system": sistema, "code": codigo}]}
    if texto:
        c["coding"][0]["display"] = str(texto)
        c["text"] = str(texto)
    return c


def bundle_desde_tabla(tabla, fecha_ingreso="2026-11-02"):
    """Arma un Bundle FHIR R4 con las historias de una tabla del contrato (sirve de ejemplo para probar la entrada)."""
    inv = lambda tabla_hl7: {v: k for k, v in tabla_hl7.items()}      # noqa: E731
    pri, proc, dest, sexo = inv(PRIORIDAD), inv(PROCEDENCIA), inv(DESTINO), inv(SEXO)
    entradas = []
    for f in tabla.to_dict("records"):
        eid = str(f["id_epicrisis"])
        ini = pd.Timestamp(fecha_ingreso)
        fin = ini + pd.Timedelta(days=float(f.get("estancia_dias") or 3))
        nac = ini - pd.DateOffset(years=int(float(f.get("edad") or 60)))
        entradas.append({"resource": {"resourceType": "Patient", "id": f"pac-{eid}",
                                      "gender": sexo.get(f.get("sexo"), "unknown"), "birthDate": f"{nac:%Y-%m-%d}"}})
        enc = {"resourceType": "Encounter", "id": eid, "status": "finished",
               "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": "IMP", "display": "inpatient encounter"},
               "subject": {"reference": f"Patient/pac-{eid}"},
               "period": {"start": f"{ini:%Y-%m-%dT%H:%M:%S}", "end": f"{fin:%Y-%m-%dT%H:%M:%S}"},
               "serviceType": {"text": str(f.get("servicio") or "")},
               "hospitalization": {
                   "admitSource": _concepto("http://terminology.hl7.org/CodeSystem/admit-source",
                                            proc.get(f.get("procedencia"), "other"), f.get("procedencia")),
                   "dischargeDisposition": _concepto("http://terminology.hl7.org/CodeSystem/discharge-disposition",
                                                     dest.get(f.get("destino_alta"), "oth"), f.get("destino_alta"))}}
        if f.get("tipo_ingreso") in pri:
            enc["priority"] = {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ActPriority",
                                           "code": pri[f["tipo_ingreso"]]}]}
        entradas.append({"resource": enc})
        entradas.append({"resource": {
            "resourceType": "DocumentReference", "id": f"doc-{eid}", "status": "current",
            "type": {"coding": [{"system": LOINC, "code": LOINC_RESUMEN_ALTA, "display": "Discharge summary"}]},
            "subject": {"reference": f"Patient/pac-{eid}"}, "context": {"encounter": [{"reference": f"Encounter/{eid}"}]},
            "content": [{"attachment": {"contentType": "text/plain; charset=utf-8",
                                        "data": base64.b64encode(str(f["texto"]).encode("utf-8")).decode("ascii")}}]}})
        version = int(float(f.get("version_cie") or 10))
        sistema = "http://hl7.org/fhir/sid/icd-10" if version == 10 else "http://hl7.org/fhir/sid/icd-9-cm"
        for i, c in enumerate(contrato.leer_codigos(f.get("codigos_cie")), start=1):
            entradas.append({"resource": {"resourceType": "Condition", "id": f"dx-{eid}-{i}",
                                          "subject": {"reference": f"Patient/pac-{eid}"},
                                          "encounter": {"reference": f"Encounter/{eid}"},
                                          "code": {"coding": [{"system": sistema, "code": c}]}}})
    return {"resourceType": "Bundle", "type": "collection", "entry": entradas}


# ---------------------------------------------------------------- base de datos
SEGUNDOS_CONSULTA = 15     # tiempo máximo de una consulta a SQLite
LARGO_MAX_TEXTO = contrato.LARGO_MAX  # el mismo tope del contrato (100 000 caracteres por historia clínica)


def leer_base(url, consulta, limite=5000, segundos=SEGUNDOS_CONSULTA):
    """Ejecuta una consulta de solo lectura y devuelve las historias del contrato. url: ruta de un archivo SQLite o
    URL de SQLAlchemy (por ejemplo, postgresql+psycopg://usuario@servidor/base). En SQLite, la consulta se corta a los
    `segundos`. En los otros motores, la solo lectura y el tiempo máximo los pone la cuenta con que se conecta: se usa
    una cuenta que solo puede leer."""
    if not SOLO_SELECT.match(consulta or "") or ";" in consulta.strip().rstrip(";"):
        raise ErrorInteroperabilidad("Solo se admite una consulta SELECT (o WITH … SELECT), sin otras sentencias.")
    consulta = consulta.strip().rstrip(";")
    url = str(url).strip()
    ruta = url[len("sqlite:///"):] if url.startswith("sqlite:///") else url
    if "://" not in ruta:
        if not Path(ruta).is_file():
            raise ErrorInteroperabilidad(f"No se encontró la base SQLite {ruta}.")
        limite_t = time.monotonic() + segundos
        con = None
        try:
            con = sqlite3.connect(f"file:{Path(ruta).as_posix()}?mode=ro", uri=True)     # solo lectura
            con.set_progress_handler(lambda: int(time.monotonic() > limite_t), 10_000)
            df = pd.read_sql_query(f"SELECT * FROM ({consulta}) LIMIT {int(limite)}", con)
        except (sqlite3.Error, pd.errors.DatabaseError, ValueError) as e:   # pandas envuelve el error de sqlite3
            if time.monotonic() > limite_t:
                raise ErrorInteroperabilidad(f"La consulta pasó de {segundos} segundos y se detuvo.") from None
            raise ErrorInteroperabilidad(f"La base rechazó la consulta: {str(e)[:200]}") from None
        finally:
            if con is not None:
                con.close()
    else:
        try:
            import sqlalchemy
        except ImportError:
            raise ErrorInteroperabilidad("Para conectarse a ese motor se instala SQLAlchemy y el controlador del motor.") from None
        try:
            motor = sqlalchemy.create_engine(url)
            with motor.connect() as c:
                df = pd.read_sql_query(sqlalchemy.text(f"SELECT * FROM ({consulta}) AS q"), c).head(int(limite))
        except Exception as e:                                   # noqa: BLE001 — el motor puede lanzar muchos tipos
            raise ErrorInteroperabilidad(f"No se pudo leer la base: {type(e).__name__}: {str(e)[:200]}") from None
    falta = {"id_epicrisis", "texto"} - set(df.columns)
    if falta:
        raise ErrorInteroperabilidad(f"La consulta no devuelve las columnas {sorted(falta)} (use AS para renombrar).")
    largos = df["texto"].astype(str).str.len()
    if (largos > LARGO_MAX_TEXTO).any():
        raise ErrorInteroperabilidad(f"{int((largos > LARGO_MAX_TEXTO).sum())} historias pasan de {contrato.miles(LARGO_MAX_TEXTO)} "
                                     "caracteres de texto; no parecen epicrisis y no se procesan.")
    df = df.astype(object).where(df.notna(), None)
    return [contrato.desde_fila(r) for r in df.to_dict("records")]


def crear_base_demo(ruta, tabla):
    """Base SQLite inventada de demostración, con una tabla “historias” en el formato del contrato."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if ruta.exists():
        ruta.unlink()
    con = sqlite3.connect(ruta)
    try:
        tabla.to_sql("historias", con, index=False)
        con.commit()
    finally:
        con.close()
    return ruta


# ---------------------------------------------------------------- FHIR R4: salida
def _id_fhir(x):
    """El id de FHIR admite letras, dígitos, “-” y “.”, hasta 64 caracteres: “HC_001” → “HC-001”."""
    return re.sub(r"[^A-Za-z0-9\-.]", "-", str(x))[:64]

def _evento_fhir(id_ev, nombre):
    """CodeableConcept del Id. de Evento; sin display ni text vacíos cuando el Id. no está en el catálogo."""
    coding = {"system": SISTEMA_ANEXO02, "code": str(id_ev)}
    if nombre:
        return {"coding": [coding | {"display": nombre}], "text": nombre}
    return {"coding": [coding]}


def bundle_eventos(eventos, nombres, fecha=None):
    """Bundle FHIR R4 (collection) con un AdverseEvent por ERSP confirmado. eventos: tabla de almacen.eventos()."""
    entradas = []
    for f in eventos.to_dict("records"):
        r = {"resourceType": "AdverseEvent", "id": f"ersp-{int(f['id'])}", "actuality": "actual",
             "event": _evento_fhir(int(f["id_ev"]), nombres.get(int(f["id_ev"]))),
             "subject": {"display": "Paciente de la historia clínica " + (f["id_epicrisis"] or "sin historia asociada")},
             "date": str(f["fecha"]), "recorder": {"display": str(f["revisor"])},
             "location": {"display": f"{f['servicio']} · proceso {f['proceso']}"}}
        if f.get("id_epicrisis"):
            r["encounter"] = {"reference": f"Encounter/{_id_fhir(f['id_epicrisis'])}"}
        entradas.append({"fullUrl": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, SISTEMA_ANEXO02 + str(f['id']))}",
                         "resource": r})
    marca = fecha or datetime.now(timezone.utc)
    return {"resourceType": "Bundle", "type": "collection", "timestamp": marca.isoformat(timespec="seconds"),
            "entry": entradas}
