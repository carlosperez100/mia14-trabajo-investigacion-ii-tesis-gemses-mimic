# -*- coding: utf-8 -*-
"""
CONTRATO DE ENTRADA Y SALIDA del detector (versión 1.2).

Entrada, una fila por epicrisis:
  id_epicrisis  identificador que asigna el usuario: letras, dígitos, guion, guion bajo o punto, hasta 64 caracteres.
                No debe ser un identificador de MIMIC-IV.
  texto         la epicrisis, una cadena de 100 a 100 000 caracteres, en el idioma del modelo cargado: inglés el de la tesis
                (MIMIC-IV) y español el de demostración (su ficha declara el idioma). El mínimo se cuenta sin los espacios
                de los bordes, porque el corpus de entrenamiento descartó las notas más cortas (config/config.yaml,
                preprocesado.largo_min_texto). El máximo se cuenta sobre el texto completo, con sus espacios, porque el
                detector procesa el texto completo. Ver la versión 1.2.
  variables     las 18 variables de la hospitalización del bloque C (src/variables_dominio.py), todas opcionales. El
                faltante se imputa igual que en el entrenamiento (src/features.py): mediana y marca de faltante en las
                numéricas, “Sin dato” en las categóricas y 0 en las binarias. Las numéricas deben ser finitas y no
                negativas, y las binarias, 0 o 1. Las categorías son las del entrenamiento del modelo (MIMIC-IV en el de la
                tesis; las de prototipo/modelo_demo.py en el de demostración); una categoría que el modelo no vio
                va a la categoría “infrecuente” si el codificador la formó en el entrenamiento y, si no, queda en ceros.
  codigos_cie   códigos CIE del alta (opcional), con o sin punto; version_cie 9 o 10 (por defecto, 10).
Una fila que no cumple el contrato se rechaza con su motivo, sin detener el resto del lote. Si su identificador no es
válido, se la nombra por su número de fila, para no repetir en pantalla un valor que podría contener texto.

Salida, una fila por epicrisis: la probabilidad, la marca (probabilidad de 0.5 o más, el corte de la detección del
plan de tesis), los códigos de evento encontrados, la cola a la que pasa y la huella SHA-256 del modelo que la calculó.
La salida no repite el texto de la epicrisis.

Versión 1.1: la salida agrega eventos_anexo02, los Id. de Evento del Anexo N.° 02 que propone el modelo que acompaña al
de demostración (prototipo/anexo02_texto.py), con su probabilidad, solo en las historias marcadas. Con el modelo de la
tesis, que no identifica el evento, la lista queda vacía.

Versión 1.2: el texto tiene un largo máximo de 100 000 caracteres. Antes no lo tenía, y en la prueba de carga de la semana 15
una historia de 1 000 000 de caracteres se aceptó y tardó más de un segundo (entregables/semana15, Anexo A.6). El tope sale
de tres datos. La epicrisis más larga del corpus tiene 58 156 caracteres (reportes/eda_resumen.json, 70 000 epicrisis), de
modo que 100 000 deja un margen de 1.7 veces. En la misma prueba, la historia de 100 000 caracteres respondió en 101 ms
(mediana de tres). Y 100 000 era el tope que ya aplicaba la lectura desde una base (prototipo/interoperabilidad.py).
En la detección, la fila que pasa el tope se rechaza con su motivo, como las demás. La lectura desde una base, en cambio,
rechaza la consulta entera si alguna historia pasa el tope, porque eso indica que la consulta no devuelve epicrisis.
"""
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

VERSION = "1.2"
CORTE = 0.5          # detección = probabilidad de 0.5 o más (plan de tesis, Tabla 1, definición de términos)
LARGO_MIN = 100      # config/config.yaml, preprocesado.largo_min_texto
LARGO_MAX = 100_000  # la epicrisis más larga del corpus tiene 58 156 caracteres (reportes/eda_resumen.json)

# Mismo orden que columnas_dominio() de src/features.py (numéricas, categóricas y binarias de los grupos
# paciente, servicio, hospital y atención). tests/test_contrato.py verifica que coinciden.
NUMERICAS = ["edad", "horas_emergencia", "n_servicios", "estancia_dias", "n_traslados", "n_unidades", "dias_uci",
             "n_medicamentos", "n_cultivos"]
CATEGORICAS = ["sexo", "tipo_ingreso", "procedencia", "seguro", "servicio", "servicio_alta", "destino_alta"]
BINARIAS = ["servicio_quirurgico", "uci"]
VARIABLES = NUMERICAS + CATEGORICAS + BINARIAS

# Nombres en castellano, tomados del docstring de src/variables_dominio.py
ETIQUETAS = {
    "edad": "Edad (años)", "horas_emergencia": "Horas en emergencia", "n_servicios": "N.° de servicios distintos",
    "estancia_dias": "Estancia (días)", "n_traslados": "N.° de traslados", "n_unidades": "N.° de unidades distintas",
    "dias_uci": "Días en UCI", "n_medicamentos": "N.° de medicamentos distintos prescritos",
    "n_cultivos": "N.° de muestras para cultivo microbiológico", "sexo": "Sexo", "tipo_ingreso": "Tipo de ingreso",
    "procedencia": "Procedencia", "seguro": "Seguro", "servicio": "Servicio al ingreso", "servicio_alta": "Servicio al alta",
    "destino_alta": "Destino al alta", "servicio_quirurgico": "Pasó por un servicio quirúrgico", "uci": "Pasó por UCI",
}

COLAS = {
    "sin_codigo": "Posible evento sin código",
    "con_codigo": "Marcada, con código de evento",
    "no_marcada": "No marcada",
}

_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


@dataclass
class Epicrisis:
    id_epicrisis: str
    texto: str
    variables: dict = field(default_factory=dict)
    codigos_cie: list = field(default_factory=list)
    version_cie: int = 10


@dataclass
class Deteccion:
    id_epicrisis: str
    probabilidad: float
    marca: bool
    sin_codigo: bool
    cola: str
    codigos_evento: list
    corte: float
    modelo_sha256: str
    modelo_tipo: str
    eventos_anexo02: list = field(default_factory=list)
    version_contrato: str = VERSION
    fecha_hora: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def como_dict(self):
        return asdict(self)


def miles(n):
    """Entero con los miles separados por un espacio que no se parte (100 000). Se usa U+00A0, que existe en la página de
    códigos de la consola de Windows (cp1252), para que lote.py pueda imprimir el motivo con la salida redirigida."""
    return f"{int(n):,}".replace(",", "\u00a0")


def vacio(v):
    """None, NaN o texto en blanco."""
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and not v.strip()


def leer_codigos(valor):
    """Separa una cadena de códigos (“T81.4XXA; I10”) en una lista. Acepta también una lista."""
    if vacio(valor):
        return []
    if isinstance(valor, (list, tuple)):
        return [str(c).strip() for c in valor if not vacio(c)]
    return [c for c in re.split(r"[;,\s]+", str(valor).strip()) if c]


def version_valida(v):
    """9 o 10 (también “9”, “10” o “10.0”); vacío vale 10. Devuelve None si no es una versión admitida."""
    if vacio(v):
        return 10
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return int(x) if x in (9.0, 10.0) else None


def id_valido(v):
    """El identificador cumple el contrato: de 1 a 64 letras, dígitos, guiones, guiones bajos o puntos."""
    return bool(_ID.match(str(v or "")))


def etiqueta_segura(ep, i):
    """Nombre con que se informa una fila rechazada: su identificador si es válido o, si no, su número de fila."""
    return ep.id_epicrisis if id_valido(ep.id_epicrisis) else f"fila {i + 1}"


def validar(ep):
    """Devuelve la lista de errores de una epicrisis (vacía si cumple el contrato)."""
    errores = []
    if not id_valido(ep.id_epicrisis):
        errores.append("id_epicrisis: use de 1 a 64 caracteres entre letras, dígitos, guion, guion bajo o punto.")
    texto = "" if ep.texto is None else ep.texto
    if not isinstance(texto, str):
        errores.append("texto: debe ser una cadena de caracteres.")
    elif len(texto.strip()) < LARGO_MIN:
        errores.append(f"texto: la epicrisis debe tener {LARGO_MIN} caracteres o más, como en el entrenamiento.")
    elif len(texto) > LARGO_MAX:                      # el máximo, sobre el texto completo que procesa el detector
        errores.append(f"texto: la epicrisis no puede pasar de {miles(LARGO_MAX)} caracteres (tiene {miles(len(texto))}).")
    for nombre, valor in (ep.variables or {}).items():
        if nombre not in VARIABLES:
            errores.append(f"{nombre}: no es una de las 18 variables del contrato.")
            continue
        if vacio(valor):
            continue
        if nombre in NUMERICAS or nombre in BINARIAS:
            try:
                x = float(valor)
            except (TypeError, ValueError):
                errores.append(f"{nombre}: debe ser un número.")
                continue
            if math.isnan(x):
                continue
            if math.isinf(x):
                errores.append(f"{nombre}: debe ser un número finito.")
                continue
            if x < 0:
                errores.append(f"{nombre}: no admite valores negativos.")
            if nombre in BINARIAS and x not in (0.0, 1.0):
                errores.append(f"{nombre}: debe ser 0 o 1.")
    if version_valida(ep.version_cie) is None:
        errores.append("version_cie: debe ser 9 o 10.")
    return errores


def a_tabla(epicrisis):
    """Arma la tabla que recibe el pipeline: columna “text” más las 18 variables, con NaN en los faltantes."""
    filas = []
    for ep in epicrisis:
        fila = {"text": ep.texto}
        v = ep.variables or {}
        for n in NUMERICAS + BINARIAS:
            fila[n] = np.nan if vacio(v.get(n)) else float(v[n])
        for n in CATEGORICAS:
            fila[n] = np.nan if vacio(v.get(n)) else str(v[n]).strip()
        filas.append(fila)
    t = pd.DataFrame(filas, columns=["text"] + VARIABLES)
    t[NUMERICAS + BINARIAS] = t[NUMERICAS + BINARIAS].astype(float)
    t[CATEGORICAS] = t[CATEGORICAS].astype(object)
    return t


def desde_fila(fila):
    """Epicrisis a partir de una fila de un CSV de entrada (columnas del contrato; las ausentes quedan vacías).
    Una version_cie no admitida se conserva tal cual, para que validar() rechace la fila sin detener el lote."""
    version = fila.get("version_cie")
    return Epicrisis(
        id_epicrisis=str(fila.get("id_epicrisis", "")).strip(),
        texto=str(fila.get("texto", "") if not vacio(fila.get("texto")) else ""),
        variables={n: fila.get(n) for n in VARIABLES if n in fila},
        codigos_cie=leer_codigos(fila.get("codigos_cie")),
        version_cie=version_valida(version) or version,
    )


def tabla_salida(detecciones):
    """Salida del contrato, una fila por epicrisis y sin el texto; codigos_evento lista solo los códigos de evento."""
    filas = []
    for d in detecciones:
        f = d.como_dict()
        f["codigos_evento"] = "; ".join(c["codigo"] for c in d.codigos_evento if c.get("es_evento"))
        f["eventos_anexo02"] = "; ".join(f"{e['id_ev']} ({e['probabilidad']:.2f})" for e in d.eventos_anexo02)
        filas.append(f)
    return pd.DataFrame(filas, columns=list(Deteccion.__dataclass_fields__))


def cola(marca, sin_codigo):
    if not marca:
        return COLAS["no_marcada"]
    return COLAS["sin_codigo"] if sin_codigo else COLAS["con_codigo"]
