# -*- coding: utf-8 -*-
"""Variables de la hospitalización tomadas del texto de la historia clínica.

Nadie las llena a mano. Se leen de los encabezados y frases habituales de una epicrisis (“Servicio:”, “Destino al alta:”,
“Mujer de 78 años”, “Fecha de ingreso:”…). Lo que el texto no consigna no se inventa ni se deduce: queda sin dato y no
se considera, y el modelo lo trata igual que en el entrenamiento (src/features.py: en las numéricas, la mediana con un
indicador de faltante; en las categóricas, “Sin dato”; en las binarias, 0).

Cuando la fuente trae la variable estructurada (CSV, HL7 FHIR o base de datos), manda la fuente y el texto solo completa
lo que falta. Son reglas sobre el texto, sin modelo; cada valor queda con el fragmento de donde salió."""
import re
import unicodedata
from dataclasses import replace
from datetime import datetime

from . import contrato

_NUM = r"(\d{1,4}(?:[.,]\d+)?)"
_UCI = r"(?:la\s+)?(?:UCI|unidad\s+de\s+cuidados\s+intensivos)"
# Mención de paso por UCI, con verbo o con sustantivo (“pasó a UCI”, “ingreso a la UCI”, “traslado a UCI”).
_MENCION_UCI = re.compile(rf"(?i)\b(?:ingres[oó]|ingresad[oa]|ingreso|pas[oó]|pase|trasladad[oa]|traslad[oó]|traslado|"
                          rf"requiri[oó]|necesit[oó])\s+(?:(?:ingreso|pase|traslado)\s+)?(?:a|por|en)\s+{_UCI}")
# Negación dentro de la misma frase, antes de la mención (“no pasó a UCI”, “sin necesidad de ingreso a UCI”).
_NEGACION = re.compile(r"(?i)\b(?:no|sin|nunca|tampoco|descart\w*|evit\w*|ni)\b")
_NINGUNO = {"NINGUNO", "NINGUNA", "NO", "NO APLICA", "N/A", "NA", "-", "NINGUN", "SIN PROCEDIMIENTO"}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"\s+", " ", s).strip(" .;:,")


def _numero(s):
    return float(s.replace(",", "."))


def _seccion(texto, *nombres):
    """Valor de un encabezado “Nombre: valor” en su propia línea."""
    for n in nombres:
        m = re.search(rf"(?im)^[ \t]*{n}[ \t]*:[ \t]*(.+?)[ \t]*$", texto)
        if m and m.group(1).strip(" ."):
            return m.group(1).strip(), m.group(0).strip()
    return None, None


def _categoria(valor, opciones):
    """La categoría del modelo que nombra el valor (sin tildes ni mayúsculas; la más larga primero, para que
    “domicilio con atención domiciliaria” no quede como “domicilio”). Sin opciones, el valor normalizado."""
    v = _norm(valor)
    if not opciones:
        return v or None
    for o in sorted(opciones, key=len, reverse=True):
        if re.search(rf"(?<![A-Z]){re.escape(_norm(o))}(?![A-Z])", v):
            return o
    return None


def _fecha(s):
    for f in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%y"):
        try:
            return datetime.strptime(s.strip(" ."), f)
        except ValueError:
            pass
    return None


def extraer(texto, categorias=None):
    """{variable: (valor, fragmento)} con lo que el texto consigna. `categorias` son las del modelo
    (Detector.categorias()); un valor que no corresponde a ninguna no se toma."""
    categorias = categorias or {}
    texto = str(texto or "")
    r = {}

    def cat(var, valor, frag):
        c = _categoria(valor, categorias.get(var))
        if c is not None:
            r[var] = (c, frag)

    # Servicio: “Servicio al ingreso” o “Servicio” es el de ingreso; el de alta solo si el texto lo dice aparte.
    v, f = _seccion(texto, r"servicio\s+(?:al|de)\s+ingreso", r"servicio")
    if v:
        cat("servicio", v, f)
    v, f = _seccion(texto, r"servicio\s+(?:al|de)\s+alta")
    if v:
        cat("servicio_alta", v, f)
    for var, nombres in (("destino_alta", (r"destino\s+al\s+alta", r"destino")),
                         ("tipo_ingreso", (r"tipo\s+de\s+ingreso",)),
                         ("procedencia", (r"procedencia",)),
                         ("seguro", (r"seguro", r"financiador", r"iafas"))):
        v, f = _seccion(texto, *nombres)
        if v:
            cat(var, v, f)

    # Sexo y edad: “Mujer de 78 años”, “Varón de 65 años”, o los encabezados “Sexo:” y “Edad:”.
    m = re.search(rf"(?i)\b(mujer|var[oó]n|hombre|paciente\s+(?:femenina|masculino))\s+de\s+(\d{{1,3}})\s+años", texto)
    if m:
        sexo = "Mujer" if _norm(m.group(1)) in ("MUJER", "PACIENTE FEMENINA") else "Hombre"
        cat("sexo", sexo, m.group(0))
        r["edad"] = (int(m.group(2)), m.group(0))
    v, f = _seccion(texto, r"sexo")
    if v and "sexo" not in r:
        n = _norm(v)
        sexo = "Mujer" if n in ("F", "FEMENINO", "MUJER") else "Hombre" if n in ("M", "MASCULINO", "VARON", "HOMBRE") else None
        if sexo:
            cat("sexo", sexo, f)
    v, f = _seccion(texto, r"edad")
    if v and "edad" not in r:
        m = re.match(r"(\d{1,3})\s*(\w*)", v)
        if m and not re.match(r"(?i)(mes|d[ií]a|sem|hora)", m.group(2)):    # “8 meses” no son 8 años
            r["edad"] = (int(m.group(1)), f)

    # Estancia: fechas de ingreso y alta, o “Estancia: N días”.
    vi, fi = _seccion(texto, r"fecha\s+de\s+ingreso")
    va, fa = _seccion(texto, r"fecha\s+de\s+alta")
    di, da = (_fecha(vi) if vi else None), (_fecha(va) if va else None)
    if di and da and da >= di:
        r["estancia_dias"] = (float((da - di).days), f"{fi} · {fa}")
    else:
        m = re.search(rf"(?i)\bestancia(?:\s+hospitalaria)?\s*(?::|de)\s*{_NUM}\s*d[ií]as?\b(?!\s+en\s+{_UCI})", texto)
        if m:                                       # “estancia de 3 días en UCI” no es la estancia hospitalaria
            r["estancia_dias"] = (_numero(m.group(1)), m.group(0))

    m = re.search(rf"(?i){_NUM}\s*horas?\s+en\s+(?:el\s+servicio\s+de\s+)?emergencia", texto)
    if m:
        r["horas_emergencia"] = (_numero(m.group(1)), m.group(0))

    # Procedimiento quirúrgico: el encabezado de la epicrisis.
    m = re.search(r"(?im)^[ \t]*(procedimiento\s+quir[uú]rgico[^:\n]*):[ \t]*(.+?)[ \t]*$", texto)
    valor = _norm(m.group(2)).strip(" .") if m else ""
    if m and valor not in _NINGUNO and not re.match(r"(NO|SIN|NINGUN)\b", valor):   # “ninguno”, “no se realizó”
        r["servicio_quirurgico"] = (1, m.group(0).strip()[:90])

    # UCI: cada mención se lee con lo que la precede en la misma frase. Una mención afirmada basta para 1; si todas
    # están negadas, 0.
    afirmada = negada = None
    for m in _MENCION_UCI.finditer(texto):
        inicio = max(texto.rfind(c, 0, m.start()) for c in ".;,:\n")
        frase = texto[inicio + 1:m.end()].strip()
        if _NEGACION.search(texto[inicio + 1:m.start()]):
            negada = negada or frase
        else:
            afirmada = afirmada or frase
    if afirmada:
        r["uci"] = (1, afirmada[-90:])
    elif negada:
        r["uci"] = (0, negada[-90:])
    m = re.search(rf"(?i){_NUM}\s*d[ií]as?\s+en\s+{_UCI}", texto)
    if m and r.get("uci", (1,))[0] == 1:
        r["dias_uci"] = (_numero(m.group(1)), m.group(0))
        r.setdefault("uci", (1, m.group(0)))
    return r


def completar(ep, categorias=None):
    """La historia con las variables del texto donde la fuente no trae la suya. Devuelve (historia, tomadas del texto).
    Un texto que no es cadena o que pasa el largo máximo del contrato no se lee: el contrato lo rechaza después."""
    if not isinstance(ep.texto, str) or len(ep.texto) > contrato.LARGO_MAX:
        return ep, {}
    tomadas = {k: v for k, v in extraer(ep.texto, categorias).items()
               if k in contrato.VARIABLES and (ep.variables or {}).get(k) in (None, "")}
    if not tomadas:
        return ep, {}
    return replace(ep, variables={**(ep.variables or {}), **{k: v for k, (v, _) in tomadas.items()}}), tomadas


def resumen(variables_fuente, tomadas):
    """Filas para mostrar: cada variable con su valor y de dónde salió, o “No consta” si no se considera."""
    filas = []
    for n in contrato.VARIABLES:
        if n in tomadas:
            valor, frag = tomadas[n]
            origen = "Historia clínica: “" + (frag if len(frag) <= 90 else frag[:87] + "…") + "”"
        elif (variables_fuente or {}).get(n) not in (None, ""):
            valor, origen = variables_fuente[n], "Fuente estructurada"
        else:
            valor, origen = "No consta", "No se considera"
        filas.append({"Variable": contrato.ETIQUETAS[n], "Valor": str(valor), "De dónde sale": origen})
    return filas
