# -*- coding: utf-8 -*-
"""
ASPECTO de la interfaz: estilos, imágenes y piezas HTML (portada, encabezados, tarjetas, avisos y créditos).

No calcula ni decide nada: recibe los textos y los conteos que ya calcularon app.py y vistas_ciclo.py, y los escapa antes
de mostrarlos. Los estilos están en diseno.css. Las imágenes y las tipografías están en static/ y las sirve la propia
aplicación (server.enableStaticServing): la página no pide nada a otros sitios. Las fotos no están en el repositorio,
porque su licencia no permite distribuirlas sueltas (static/LICENCIAS.md); sin ellas, cada una deja un panel con el emblema.
"""
import base64
import html
import re
import unicodedata
from pathlib import Path

import streamlit as st

CARPETA = Path(__file__).resolve().parent
ESTATICOS = CARPETA / "static"
EMBLEMA = ESTATICOS / "img" / "emblema.svg"

TITULO_TESIS = ("Detección Automatizada y Priorización de Eventos Adversos en Notas Clínicas mediante un Flujo de Procesamiento "
                "(Pipeline) de NLP y Aprendizaje Automático — Aplicación de la Matriz de Priorización del Modelo GEMSES sobre "
                "MIMIC-IV")
# Posición de cada pestaña de app.py. Las tarjetas y los botones de la portada abren la pestaña por esta posición.
PESTANAS = ["Inicio", "Tablero", "1 · Identificar", "2 · Validar", "3 · Priorizar", "4 · Gestionar",
            "5 · Verificar y proyectar", "Aprendizaje", "Acerca del sistema"]

# Imagen de cada servicio. Se compara el nombre del servicio sin tildes y en mayúsculas, en este orden: la primera regla
# que se cumple decide. “ UCI ”, con espacios, es la palabra completa. Un servicio que no está en la lista lleva la imagen
# de hospitalización.
_SERVICIOS = [(("INTENSIV", " UCI "), "servicio_cuidados_intensivos"), (("CARDIOVASCULAR", "CARDIACA"), "servicio_cirugia_cardiovascular"),
              (("EMERGENCIA", "URGENCIA"), "servicio_emergencia"), (("TRAUMATOL", "ORTOPED"), "servicio_traumatologia"),
              (("NEURO",), "servicio_neurologia"), (("CARDIOL",), "servicio_cardiologia"), (("CIRUG",), "servicio_cirugia_general"),
              (("MEDICINA",), "servicio_medicina")]
IMAGEN_SERVICIO_GENERICA = "servicio_hospitalizacion"
# Servicios que se muestran mientras no hay ERSP confirmados: los del historial inventado y los de las historias al azar.
SERVICIOS_DEMO = ["MEDICINA", "TRAUMATOLOGÍA", "UNIDAD DE CUIDADOS INTENSIVOS", "CIRUGÍA GENERAL", "CARDIOLOGÍA",
                  "CIRUGÍA CARDIOVASCULAR", "EMERGENCIA", "NEUROLOGÍA"]

# Autoría de cada imagen, según el registro de Pixabay con el que se descargó. “video” es un fotograma de un video.
CREDITOS = {
    "portada": ("Portada", "fernandozhiminaicela", "imagen", 4099432),
    "servicio_medicina": ("Medicina", "AndrzejRembowski", "imagen", 4135835),
    "servicio_traumatologia": ("Traumatología", "Hassas_Arts", "video", 49814),
    "servicio_cuidados_intensivos": ("Cuidados intensivos", "usuario 1662222", "imagen", 1802679),
    "servicio_cirugia_general": ("Cirugía general", "sasint", "imagen", 1822458),
    "servicio_cardiologia": ("Cardiología", "OsloMetX", "imagen", 3089883),
    "servicio_cirugia_cardiovascular": ("Cirugía cardiovascular", "AhmadArdity", "imagen", 5051150),
    "servicio_emergencia": ("Emergencia", "Tho-Ge", "imagen", 7169169),
    "servicio_neurologia": ("Neurología", "Hassas_Arts", "video", 49809),
    "servicio_hospitalizacion": ("Otros servicios", "Parentingupstream", "imagen", 840127),
    "etapa_identificar": ("Identificar", "u_6inp0xwmz2", "imagen", 10177812),
    "etapa_validar": ("Validar", "lUQZ707", "video", 26732),
    "etapa_priorizar": ("Priorizar", "dmchannelsng", "imagen", 4904921),
    "etapa_gestionar": ("Gestionar", "sasint", "imagen", 1807541),
    "etapa_verificar": ("Verificar", "Hassas_Arts", "video", 49815),
}


# ---------------------------------------------------------------- rutas y estilos
def ruta(archivo=""):
    """Ruta absoluta de un archivo de static/, con la ruta base del servidor si la hay (por ejemplo, /tesis)."""
    base = (st.get_option("server.baseUrlPath") or "").strip("/")
    return (f"/{base}" if base else "") + "/app/static" + (f"/{archivo}" if archivo else "")


def estilos():
    """Hoja de estilos con las rutas ya resueltas. El emblema va dentro de ella, porque Streamlit no entrega los .svg como imagen."""
    emblema = "data:image/svg+xml;base64," + base64.b64encode(EMBLEMA.read_bytes()).decode("ascii")
    css = (CARPETA / "diseno.css").read_text(encoding="utf-8")
    return "<style>" + css.replace("__ESTATICOS__", ruta()).replace("__EMBLEMA__", emblema) + "</style>"


# Las pestañas de Streamlit solo se abren con un clic en ellas. Este guion, que se agrega una sola vez a la página, hace
# ese clic cuando se pulsa una pieza con data-ir, y lleva la vista al inicio de la pestaña. Si no se ejecuta, las
# pestañas siguen funcionando igual.
GUION_PESTANAS = """
try { const d = window.parent.document; d.documentElement.lang = 'es';
  if (!d.getElementById('ir-a-pestana')) { const s = d.createElement('script'); s.id = 'ir-a-pestana';
    s.textContent = `document.addEventListener('click', function (e) {
      const pieza = e.target.closest('[data-ir]'), tab = e.target.closest('[data-testid="stTab"]');
      if (!pieza && !tab) return;
      if (pieza) { const t = document.querySelectorAll('[data-testid="stTab"]')[Number(pieza.dataset.ir)];
        if (t) { t.click(); t.focus({preventScroll: true}); } return; }
      const m = document.querySelector('[data-testid="stMain"]'); if (m) m.scrollTo({top: 0}); });`;
    d.head.appendChild(s); } } catch (e) {}
"""


# ---------------------------------------------------------------- piezas
def hay_foto(nombre):
    return (ESTATICOS / "img" / f"{nombre}.webp").is_file()


def hay_fotos():
    return any(hay_foto(nombre) for nombre in CREDITOS)


def nota_fotos():
    return " Imágenes referenciales." if hay_fotos() else ""


def plano(texto):
    """Texto que escribió una persona, para mostrarlo tal cual dentro de Markdown: sin enlaces, imágenes ni formato. Una dirección
    web o de correo se vuelve enlace aunque lleve signos escapados. Por eso se le intercala un carácter invisible (U+2060)."""
    escapado = re.sub(r"([\\`*_\[\]!<>$~|#&])", r"\\\1", str(texto))
    return re.sub(r":(?=\S)|@(?=\S)|www(?=\.)", lambda m: m.group() + "\u2060", escapado, flags=re.I)


def texto_clinico(texto, clase=""):
    """El texto de una historia clínica, letra por letra. Va con st.html: con st.markdown, lo que sigue a una línea en blanco se
    interpreta como formato, y un “#”, un “*” o un “$” cambian lo que lee quien valida."""
    return f'<div class="epicrisis notranslate{" " + clase if clase else ""}" translate="no">{html.escape(str(texto))}</div>'


def _img(nombre, alt="", ansiosa=False):
    if not hay_foto(nombre):
        return '<span class="panel-emblema" aria-hidden="true"></span>'
    return (f'<img src="{ruta(f"img/{nombre}.webp")}" alt="{html.escape(alt)}"'
            + ("" if ansiosa else ' loading="lazy"') + ">")


def marca():
    return ('<div class="marca"><span class="rotulo">Prototipo del sistema</span><span class="nombre">Detector de eventos '
            'adversos</span><span class="ciclo">Identificar → validar → priorizar → gestionar → verificar</span></div>')


def ficha_modelo(titulo, texto, huella):
    return (f'<div class="modelo"><b>{html.escape(titulo)}</b>{html.escape(texto)}<br>Huella SHA-256 del modelo: '
            f'<code>{html.escape(huella)}…</code></div>')


def aviso(texto):
    return f'<div class="aviso" role="note">{html.escape(texto)}</div>'


def texto_aviso(servidor, demo):
    """Aviso permanente de la parte superior. En el servidor se muestra siempre; en local, solo con el modelo de demostración."""
    modelo = "Demostración sin valor clínico: el modelo activo se entrenó con historias clínicas inventadas" if demo else ""
    if not servidor:
        return modelo + "." if modelo else ""
    return (modelo + " y esta copia está pensada para usarse solo con ellas." if modelo else
            "Esta copia está pensada para usarse solo con historias clínicas inventadas.") + (
        " No ingrese historias clínicas ni datos de pacientes reales, ni notas de MIMIC-IV. Lo que se cargue lo ven todos los "
        "usuarios con acceso y se elimina con “Borrar todo lo cargado”, en la barra lateral.")


def enlace_vigia():
    """En el servidor, el prototipo es un módulo de GEM·VigIA y comparte su dominio: el enlace vuelve a su página de inicio."""
    return '<a class="volver" href="/inicio">Volver a GEM·VigIA</a>'


def seccion(titulo, texto=""):
    return f'<div class="seccion"><h2>{html.escape(titulo)}</h2>' + (f"<span>{html.escape(texto)}</span>" if texto else "") + "</div>"


def encabezado(rotulo, titulo, texto, imagen=None):
    foto = _img(imagen) if imagen else ""
    return (f'<header class="encabezado{"" if imagen else " sin-foto"}"><div><span class="rotulo">{html.escape(rotulo)}</span>'
            f"<h2>{html.escape(titulo)}</h2><p>{html.escape(texto)}</p></div>{foto}</header>")


def portada_texto(rotulo, titulo, texto):
    return (f'<div class="portada"><span class="rotulo">{html.escape(rotulo)}</span><h1>{html.escape(titulo)}</h1>'
            f"<p>{html.escape(texto)}</p></div>")


def portada_foto():
    return (f'<figure class="foto-portada">{_img("portada", "Una mano con guante sobre el brazo de una persona atendida", True)}'
            + ("<figcaption>Imagen referencial.</figcaption>" if hay_foto("portada") else "") + "</figure>")


def estado(pares):
    """Línea de conteos: [(número, texto)]."""
    return '<div class="estado">' + "".join(f"<span><b>{html.escape(str(n))}</b>{html.escape(t)}</span>" for n, t in pares) + "</div>"


def botones(pares):
    """Botones que abren una pestaña: [(texto, nombre de la pestaña)]. El primero va resaltado."""
    return '<div class="botones">' + "".join(
        f'<button type="button" class="boton{" lleno" if i == 0 else ""}" data-ir="{PESTANAS.index(p)}">{html.escape(t)}</button>'
        for i, (t, p) in enumerate(pares)) + "</div>"


def franja(titulo, texto, boton, pestana):
    """Aviso de ancho completo con un botón que abre una pestaña."""
    return (f'<div class="franja"><div><span class="titulo">{html.escape(titulo)}</span><span class="texto">{html.escape(texto)}</span></div>'
            f'<button type="button" class="boton" data-ir="{PESTANAS.index(pestana)}">{html.escape(boton)}</button></div>')


def _dato(numero, texto):
    return f'<span class="dato"><b>{html.escape(str(numero))}</b>{html.escape(texto)}</span>' if numero is not None else ""


def tarjetas_etapas(etapas):
    """Una tarjeta por etapa: [(imagen, título, texto, pestaña, número o None, rótulo del número)]."""
    piezas = [f'<button type="button" class="tarjeta" data-ir="{PESTANAS.index(p)}">{_img(imagen)}<span class="cuerpo">'
              f'<span class="orden">Etapa {i}</span><span class="titulo">{html.escape(titulo)}</span>'
              f'<span class="texto">{html.escape(texto)}</span>{_dato(numero, rotulo)}</span></button>'
              for i, (imagen, titulo, texto, p, numero, rotulo) in enumerate(etapas, start=1)]
    return '<div class="rejilla etapas">' + "".join(piezas) + "</div>"


def _sin_tildes(texto):
    return "".join(c for c in unicodedata.normalize("NFD", str(texto).upper()) if not unicodedata.combining(c))


def imagen_servicio(servicio):
    s = " " + re.sub(r"[^A-Z0-9]+", " ", _sin_tildes(servicio)) + " "
    return next((imagen for claves, imagen in _SERVICIOS if any(c in s for c in claves)), IMAGEN_SERVICIO_GENERICA)


def nombre_servicio(servicio):
    """UNIDAD DE CUIDADOS INTENSIVOS → Unidad de Cuidados Intensivos. Las siglas de la lista quedan en mayúsculas."""
    menores, siglas = {"DE", "DEL", "LA", "LAS", "LOS", "EL", "Y", "E", "EN"}, {"UCI", "UCIN", "UTI"}
    palabras = str(servicio).split()
    return " ".join(p.lower() if p.upper() in menores and i else p.upper() if p.upper() in siglas else p.capitalize()
                    for i, p in enumerate(palabras))


def tarjetas_servicios(servicios):
    """Una tarjeta por servicio: [(servicio, número o None, rótulo del número, texto)]. Si la última fila de cuatro queda
    incompleta, se agrega una tarjeta que abre el tablero."""
    piezas = [f'<article class="tarjeta">{_img(imagen_servicio(s))}<div class="cuerpo"><span class="titulo">'
              f"{html.escape(nombre_servicio(s))}</span>" + (f'<span class="texto">{html.escape(texto)}</span>' if texto else "")
              + f"{_dato(numero, rotulo)}</div></article>" for s, numero, rotulo, texto in servicios]
    if len(servicios) % 4:
        piezas.append(f'<button type="button" class="tarjeta al-tablero" data-ir="{PESTANAS.index("Tablero")}"><span class="cuerpo">'
                      '<span class="titulo">Ver el detalle en el tablero</span><span class="texto">Por servicio, por mes y por '
                      "Id. de Evento del Anexo N.° 02.</span></span></button>")
    return '<div class="rejilla servicios">' + "".join(piezas) + "</div>"


def nivel(rotulo, n, color):
    return f'<div class="nivel" style="--color-nivel:{color}"><span>{html.escape(rotulo)}</span><b>{int(n)}</b>grupo(s)</div>'


def pasos(lista):
    """Recorrido en orden: [(título, texto, estado)], con estado “hecho”, “ahora” o “falta”. El estado también va escrito para
    los lectores de pantalla, porque en la página lo dan el color y el signo."""
    dice = {"hecho": "Hecho", "ahora": "Paso actual", "falta": "Pendiente"}
    return '<ol class="pasos">' + "".join(
        f'<li class="paso {estado}"><span class="numero" aria-hidden="true">{"✓" if estado == "hecho" else i}</span>'
        f'<span class="oculto">{dice[estado]}: </span><b>{html.escape(titulo)}</b><span class="texto">{html.escape(texto)}</span></li>'
        for i, (titulo, texto, estado) in enumerate(lista, start=1)) + "</ol>"


def medidas(lista):
    """Una tarjeta por medida: [(nombre, valor en uso, valor de la candidata, lectura, detalle)]. La lectura es “mejora”,
    “empeora” o “sin diferencia clara”, siempre escrita."""
    clase = {"mejora": "mejora", "empeora": "empeora"}
    return '<div class="medidas">' + "".join(
        f'<article class="medida {clase.get(lectura, "igual")}"><span class="nombre">{html.escape(nombre)}</span>'
        f'<span class="valores"><span>{html.escape(antes)}</span><span class="flecha" aria-hidden="true">→</span>'
        f'<span class="oculto">pasa a</span><b>{html.escape(despues)}</b></span>'
        f'<span class="lectura">{html.escape(lectura.capitalize())}</span><span class="detalle">{html.escape(detalle)}</span></article>'
        for nombre, antes, despues, lectura, detalle in lista) + "</div>"


def pie():
    return ('<footer class="pie">Prototipo de la tesis “' + html.escape(TITULO_TESIS) + "”. Autor: Carlos Pérez Pérez. Maestría en "
            "Inteligencia Artificial, FIIS-UNI." + (" Las imágenes son referenciales: no muestran a pacientes, personal ni "
            "establecimientos relacionados con los datos. La autoría de cada una está en “Acerca del sistema”."
            if hay_fotos() else "") + "</footer>")


def creditos():
    filas = "".join(f"<tr><td>{html.escape(uso)}</td><td>{html.escape(autor)}</td><td>Pixabay, {tipo} {numero}</td></tr>"
                    for uso, autor, tipo, numero in CREDITOS.values())
    return ('<table class="creditos"><thead><tr><th>Imagen</th><th>Autoría</th><th>Origen</th></tr></thead><tbody>' + filas
            + "</tbody></table><p class=\"nota-fotos\">Las imágenes se usan con la licencia de contenido de Pixabay, que no permite "
              "distribuirlas sueltas; por eso no están en el repositorio" + ("" if hay_fotos() else " y esta copia no las muestra")
            + ". Se recortaron, se igualó su color y en tres de ellas se borraron o difuminaron los nombres y las etiquetas de los "
              "equipos. Las tipografías EB Garamond e Inter se usan con la licencia SIL Open Font License 1.1, cuyo texto está en "
              "prototipo/static/fuentes/.</p>")
