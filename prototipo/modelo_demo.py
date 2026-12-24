# -*- coding: utf-8 -*-
"""
MODELO DE DEMOSTRACIÓN: se entrena con historias clínicas INVENTADAS en español, generadas aquí por plantillas con semilla
fija. No contiene nada de MIMIC-IV y no tiene valor clínico: sirve para que el sistema corra sin credencial (clase, docente,
Docker). El modelo de la tesis, en cambio, lee epicrisis en inglés (MIMIC-IV).

Usa la misma función de entrenamiento y la misma configuración que el modelo real (prototipo.entrenar_local), de modo
que el flujo completo (contrato, huella, ficha, detección) se prueba igual. Las etiquetas también son inventadas: una
historia generada con una frase de evento lleva y = 1 y el Id. de Evento del Anexo N.° 02 de esa frase. Con esos Id. se
entrena además el modelo que identifica el evento (prototipo/anexo02_texto.py), que el modelo de la tesis no tiene.

También genera los ERSP inventados que la pestaña de priorización usa para mostrar la Matriz con un semestre de datos.

Uso:  python -m prototipo.modelo_demo
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import anexo02_texto, ciclo, contrato, gemses
from .entrenar_local import entrenar
from .rutas import ruta_modelo_demo

SEMILLA = 42
N_EPICRISIS = 600
IDIOMA = "español"      # el modelo de la tesis lee epicrisis en inglés (MIMIC-IV); la demostración usa textos en español

# (servicio, quirúrgico, motivo de ingreso, enfermedad actual, evolución base, diagnóstico de alta, procedimiento)
ADMISIONES = [
    ("MEDICINA", 0, "Tos y fiebre", "que acude por tres días de tos productiva, fiebre y disnea; la radiografía de tórax mostró un infiltrado en el lóbulo inferior derecho.",
     "Recibió ceftriaxona y azitromicina con mejoría progresiva de la oxigenación.", "Neumonía adquirida en la comunidad", None),
    ("CARDIOLOGÍA", 0, "Disnea", "que acude por disnea progresiva, ortopnea y edema de miembros inferiores de una semana de evolución.",
     "Recibió furosemida endovenosa con buena diuresis y mejoría de los síntomas.", "Insuficiencia cardiaca sistólica crónica descompensada", None),
    ("MEDICINA", 0, "Sibilancias", "que acude por aumento de las sibilancias, tos y expectoración.",
     "Recibió broncodilatadores nebulizados, prednisona y un ciclo corto de antibióticos.", "EPOC exacerbada", None),
    ("MEDICINA", 0, "Enrojecimiento de la pierna", "que acude por enrojecimiento, calor y aumento de volumen de la pierna derecha.",
     "Recibió cefazolina endovenosa; el eritema disminuyó en los días siguientes.", "Celulitis de miembro inferior derecho", None),
    ("TRAUMATOLOGÍA", 1, "Dolor de cadera derecha", "con artrosis de cadera derecha de larga data, que ingresa para una artroplastia total de cadera programada.",
     "Se realizó la artroplastia total de cadera derecha; inició terapia física el primer día postoperatorio.",
     "Artrosis de cadera derecha, postoperada de artroplastia total de cadera", "Artroplastia total de cadera derecha"),
    ("CIRUGÍA GENERAL", 1, "Dolor en hipocondrio derecho", "que acude por dolor recurrente en hipocondrio derecho después de las comidas; la ecografía mostró cálculos en la vesícula.",
     "Se realizó una colecistectomía laparoscópica; la dieta se progresó según tolerancia.", "Colelitiasis sintomática",
     "Colecistectomía laparoscópica"),
    ("MEDICINA", 0, "Náuseas y vómitos", "con diabetes tipo 1, que acude por náuseas, vómitos y anión gap elevado.",
     "Recibió infusión de insulina y fluidos endovenosos; el anión gap se normalizó en un día.", "Cetoacidosis diabética", None),
    ("MEDICINA", 0, "Deposiciones negras", "que acude por melena y mareos; la hemoglobina al ingreso estaba baja.",
     "La endoscopía alta mostró una úlcera duodenal que se trató por vía endoscópica; inició un inhibidor de bomba de protones.",
     "Hemorragia digestiva alta por úlcera duodenal", None),
    ("NEUROLOGÍA", 0, "Debilidad del brazo izquierdo", "que acude por debilidad súbita del brazo izquierdo y disartria.",
     "La resonancia confirmó un infarto pequeño en el territorio de la arteria cerebral media derecha; inició aspirina y una estatina.",
     "Infarto cerebral isquémico agudo", None),
    ("TRAUMATOLOGÍA", 1, "Dolor de rodilla izquierda", "con artrosis severa de rodilla izquierda, que ingresa para una artroplastia total de rodilla programada.",
     "Se realizó la artroplastia total de rodilla izquierda y trabajó a diario con terapia física.",
     "Artrosis de rodilla izquierda, postoperada de artroplastia total de rodilla", "Artroplastia total de rodilla izquierda"),
    ("CIRUGÍA CARDIOVASCULAR", 1, "Dolor torácico de esfuerzo", "con enfermedad coronaria de tres vasos en el cateterismo, que ingresa para cirugía de revascularización.",
     "Se realizó la revascularización miocárdica con injertos y se extubó el mismo día de la cirugía.",
     "Enfermedad coronaria, postoperado de revascularización miocárdica", "Revascularización miocárdica con injertos"),
    ("CARDIOLOGÍA", 0, "Dolor torácico", "que acude por dolor torácico atípico; las troponinas seriadas fueron negativas.",
     "La prueba de esfuerzo no mostró isquemia inducible.", "Dolor torácico atípico, se descartó infarto de miocardio", None),
]

# Eventos inventados: (Id. de Evento del Anexo N.° 02, frases). Cada familia lleva el Id. cuyo nombre oficial nombra el
# evento que describe la frase (data/catalogos/anexo02_catalogo_231.csv); tests/test_lote.py verifica que los 13 existen.
EVENTOS = [
    (601, ["El día {d} de hospitalización presentó una infección del torrente sanguíneo asociada al catéter venoso central; los hemocultivos aislaron {org} y se retiró el catéter. Completó el tratamiento endovenoso con {abx}.",
           "La evolución se complicó con una bacteriemia asociada al catéter venoso central por {org}; se retiró el catéter y recibió {abx}."]),
    (202, ["El día {d} de hospitalización sufrió una caída de la cama sin testigos y fue encontrado en el piso; la radiografía mostró una fractura de {fx} que manejó traumatología.",
           "El día {d} de hospitalización se cayó al ir al baño sin ayuda y sufrió una fractura de {fx}."]),
    (7021, ["La evolución se complicó con una lesión renal aguda por vancomicina; se suspendió la vancomicina y la creatinina volvió hacia su valor basal.",
            "Presentó una reacción anafiláctica a {drug} con hipotensión y sibilancias, tratada con adrenalina intramuscular y corticoides.",
            "Poco después de la primera dosis de {drug} presentó una reacción alérgica con urticaria generalizada e hipotensión que requirió adrenalina."]),
    (604, ["La evolución postoperatoria se complicó con una infección superficial del sitio quirúrgico que requirió drenaje en la cama y antibióticos.",
           "El día {d} del postoperatorio la herida estaba eritematosa y con secreción purulenta, compatible con infección superficial del sitio quirúrgico; se abrió la incisión y se curó con gasa."]),
    (2017, ["Durante la hospitalización desarrolló una úlcera por presión estadio II en el sacro; se interconsultó a la enfermera de heridas.",
            "El día {d} de hospitalización el examen de la piel mostró una nueva lesión por presión estadio II en el talón, que se descargó y se curó."]),
    (2018, ["Durante la hospitalización desarrolló una úlcera por presión estadio III en el sacro, con pérdida de piel de espesor total; se interconsultó a la enfermera de heridas.",
            "El día {d} de hospitalización se encontró una nueva úlcera por presión estadio III en el talón, que requirió curaciones diarias."]),
    (607, ["El día {d} de hospitalización presentó una neumonía intrahospitalaria con fiebre y un infiltrado nuevo, tratada con antibióticos de amplio espectro.",
           "La evolución se complicó con una neumonía asociada al ventilador que requirió un ciclo prolongado de antibióticos."]),
    (8016, ["Después de la colocación de un catéter venoso central presentó un neumotórax iatrogénico que requirió un tubo de tórax.",
            "Se identificó un neumotórax después de la toracocentesis y se colocó un tubo de tórax."]),
    (8018, ["Presentó un sangrado después de {proc} que requirió la transfusión de {n} unidades de paquete globular.",
            "Presentó un sangrado activo después de {proc}, que requirió transfusión y el reingreso a sala de operaciones."]),
    (602, ["El día {d} de hospitalización presentó una infección del tracto urinario asociada a la sonda vesical; se retiró la sonda y recibió antibióticos.",
           "La evolución se complicó con una infección urinaria asociada al catéter urinario, con fiebre y piuria; se retiró la sonda."]),
    (705, ["Recibió por error una dosis doble de {drug2}, con {efecto} que se trató con {antidoto}.",
           "Se le administró dos veces la misma dosis de {drug2}, lo que produjo {efecto} y requirió {antidoto}."]),
    (206, ["El día {d} de hospitalización presentó flebitis en el sitio de la vía periférica del antebrazo, con dolor, eritema y un cordón palpable; se retiró la vía y se aplicaron compresas.",
           "Se observó flebitis en el brazo donde se infundía {abx}; se cambió el acceso venoso."]),
    (402, ["El día {d} de hospitalización la infusión se extravasó por la vía periférica, con edema y dolor del antebrazo; se retiró la vía.",
           "La vía periférica se desplazó y la solución se extravasó al tejido subcutáneo del dorso de la mano, que requirió manejo local."]),
]
SOLO_QUIRURGICOS = {604}                 # la infección del sitio quirúrgico solo cabe en un servicio quirúrgico
EXCLUYENTES = {2017: {2018}, 2018: {2017}}   # una misma historia no lleva a la vez la UPP estadio II y la III

# Frases neutras: las primeras caben en cualquier historia; las demás contradirían una frase de evento
NEUTRAS = ["El dolor se controló con analgésicos orales.", "Al alta se reiniciaron sus medicamentos habituales.",
           "Terapia física autorizó el alta.", "Los electrolitos se repusieron según necesidad.",
           "Las funciones vitales se controlaron en cada turno.", "La dieta se progresó según tolerancia.",
           "Servicio social coordinó el control con su médico de atención primaria.",
           "Recibió profilaxis de trombosis venosa profunda con heparina subcutánea.",
           "La glucosa se manejó con insulina según escala.", "Se brindó consejería para dejar de fumar.",
           "Se retiró el oxígeno y quedó con aire ambiental.", "La nutricionista revisó el plan de alimentación con el paciente.",
           "Se programó un control por consultorio externo en dos semanas.", "El paciente y su familia aceptaron el plan de alta.",
           "Enfermería reforzó la educación sobre los medicamentos nuevos.", "Se mantuvieron las medidas de prevención de caídas."]
NEUTRAS_SIN_EVENTO = ["No hubo complicaciones durante la hospitalización.", "Los hemocultivos fueron negativos.",
                      "Al alta deambulaba sin ayuda.", "Se mantuvo hemodinámicamente estable durante toda la hospitalización."]
NEUTRAS_QUIRURGICAS = ["La evolución postoperatoria fue favorable.", "Toleró bien el procedimiento."]

RELLENO = {"org": ["Staphylococcus aureus", "Klebsiella pneumoniae", "Candida albicans", "Enterococcus faecalis"],
           "abx": ["vancomicina", "cefepime", "micafungina", "daptomicina"],
           "fx": ["cadera izquierda", "muñeca derecha", "huesos propios de la nariz", "costilla"],
           "drug": ["cefazolina", "piperacilina-tazobactam", "contraste yodado", "ciprofloxacino"],
           "proc": ["el cateterismo femoral", "la biopsia renal", "la paracentesis", "la biopsia hepática"], "n": ["2", "3", "4"]}
# El error de dosis va con su efecto y su antídoto, en el mismo orden
ERROR_DOSIS = [("insulina glargina", "hipoglucemia severa", "dextrosa endovenosa"),
               ("metoprolol", "bradicardia e hipotensión", "glucagón"),
               ("oxicodona", "depresión respiratoria", "naloxona"),
               ("warfarina", "un INR supraterapéutico", "vitamina K")]

DESTINOS = ["DOMICILIO", "DOMICILIO CON ATENCIÓN DOMICILIARIA", "CENTRO DE CUIDADOS PROLONGADOS", "REHABILITACIÓN"]
PROCEDENCIAS = ["EMERGENCIA", "REFERENCIA MÉDICA", "TRASLADO DE OTRO HOSPITAL", "CONSULTA EXTERNA"]
SEGUROS = ["SIS", "EsSalud", "Privado", "Otro"]
TIPOS_NO_PROGRAMADOS = ["EMERGENCIA", "URGENCIA", "OBSERVACIÓN"]


def _rellenar(rng, frase):
    claves = {k: rng.choice(v) for k, v in RELLENO.items()}
    drug2, efecto, antidoto = ERROR_DOSIS[int(rng.integers(len(ERROR_DOSIS)))]
    return frase.format(d=int(rng.integers(2, 9)), drug2=drug2, efecto=efecto, antidoto=antidoto, **claves)


CONDICIONES = ["Estable.", "Buena.", "Estable, deambula con ayuda.", "Buena, deambula sin ayuda."]
DISPOSICIONES = {"DOMICILIO": "Domicilio.", "DOMICILIO CON ATENCIÓN DOMICILIARIA": "Domicilio con atención domiciliaria.",
                 "CENTRO DE CUIDADOS PROLONGADOS": "Centro de cuidados prolongados.", "REHABILITACIÓN": "Centro de rehabilitación."}


def generar_epicrisis(n=N_EPICRISIS, semilla=SEMILLA):
    """Tabla de historias clínicas inventadas, en español, con las 18 variables, el texto, la etiqueta inventada y y los
    Id. de Evento del Anexo N.° 02 de los eventos que se le escribieron (id_ev, separados por “;”; vacío si no hay).

    El largo y la estructura de la nota no dependen de la etiqueta: las dos clases llevan las mismas secciones y un
    número de frases parecido, para que el modelo aprenda de las frases de evento y no del largo. Las variables de la
    hospitalización tienen una asociación débil con la etiqueta."""
    rng = np.random.default_rng(semilla)
    filas = []
    for _ in range(n):
        srv, quir, motivo, enfermedad, curso, dx, proc = ADMISIONES[int(rng.integers(len(ADMISIONES)))]
        y = int(rng.random() < 0.5)
        edad = int(rng.integers(25, 91))
        sexo = str(rng.choice(["Mujer", "Hombre"]))
        n_frases = int(rng.integers(6, 11))
        resto, ids = [], []
        if y:
            posibles = [i for i, (id_ev, _) in enumerate(EVENTOS) if quir or id_ev not in SOLO_QUIRURGICOS]
            primero = int(rng.choice(posibles))
            elegidos = [primero]
            if rng.random() < 0.2:
                id1 = EVENTOS[primero][0]
                otros = [i for i in posibles if i != primero and EVENTOS[i][0] not in EXCLUYENTES.get(id1, set())]
                elegidos.append(int(rng.choice(otros)))
            for i in elegidos:
                id_ev, frases = EVENTOS[i]
                resto.append(_rellenar(rng, str(rng.choice(frases))))
                ids.append(id_ev)
            neutras = NEUTRAS
        else:
            neutras = NEUTRAS + NEUTRAS_SIN_EVENTO + (NEUTRAS_QUIRURGICAS if quir else [])
        resto += [str(x) for x in rng.choice(neutras, size=max(2, n_frases - 2 * len(resto)), replace=False)]
        rng.shuffle(resto)
        destino = str(rng.choice(DESTINOS, p=[0.4, 0.25, 0.22, 0.13] if not y else [0.32, 0.25, 0.28, 0.15]))
        procedimiento = f"Procedimiento quirúrgico o invasivo mayor: {proc}.\n\n" if proc else ""
        texto = ("Historia clínica inventada para demostración. No corresponde a ningún paciente real.\n\n"
                 f"Servicio: {srv}\n\nMotivo de ingreso: {motivo}.\n\n{procedimiento}"
                 f"Enfermedad actual: {'Mujer' if sexo == 'Mujer' else 'Varón'} de {edad} años {enfermedad}\n\n"
                 f"Evolución en la hospitalización: {' '.join([curso] + resto)}\n\nDiagnóstico de alta: {dx}.\n\n"
                 f"Destino al alta: {DISPOSICIONES[destino]}\n\nCondición al alta: {rng.choice(CONDICIONES)}\n")
        urgencia = not quir or rng.random() < 0.3
        procedencia = "EMERGENCIA" if urgencia and rng.random() < 0.8 else str(rng.choice(PROCEDENCIAS[1:]))
        uci = int(rng.random() < (0.3 if y else 0.2))
        filas.append({
            "text": texto, "y": y, "id_ev": ";".join(str(i) for i in ids), "edad": edad, "sexo": sexo,
            "horas_emergencia": float(np.round(rng.uniform(2, 14), 1)) if procedencia == "EMERGENCIA" else np.nan,
            "tipo_ingreso": "PROGRAMADO" if not urgencia else str(rng.choice(TIPOS_NO_PROGRAMADOS)),
            "procedencia": procedencia, "seguro": str(rng.choice(SEGUROS)), "servicio": srv,
            "servicio_alta": srv if rng.random() < 0.85 else "MEDICINA", "n_servicios": 1 + int(rng.random() < (0.25 if y else 0.15)),
            "servicio_quirurgico": quir, "estancia_dias": float(np.round(rng.uniform(1.5, 9) + (rng.uniform(0, 3) if y else 0), 1)),
            "n_traslados": int(rng.integers(1, 3)) + uci, "n_unidades": 1 + uci + int(rng.random() < 0.3), "uci": uci,
            "dias_uci": float(np.round(rng.uniform(0.5, 4), 1)) if uci else 0.0, "destino_alta": destino,
            "n_medicamentos": int(rng.integers(8, 30)) + (int(rng.integers(0, 5)) if y else 0),
            "n_cultivos": int(rng.integers(0, 4)) + (int(rng.integers(0, 2)) if y else 0),
        })
    return pd.DataFrame(filas)


N_AZAR = 100


def epicrisis_al_azar(n=N_AZAR, semilla=None):
    """Tanda de n epicrisis inventadas con la misma plantilla del entrenamiento y una semilla nueva, o la indicada para
    repetir una tanda. Devuelve (semilla, epicrisis del contrato). Los identificadores van de AZAR-001 en adelante, de
    modo que cada tanda reemplaza a la anterior. No llevan códigos CIE, y la etiqueta inventada no se guarda, para no
    sesgar la revisión."""
    if semilla is None:
        semilla = int(np.random.default_rng().integers(1, 1_000_000_000))
        if semilla == SEMILLA:                       # la semilla del entrenamiento no se repite
            semilla += 1
    d = generar_epicrisis(n, int(semilla))
    eps = []
    for i, f in enumerate(d.to_dict("records"), start=1):
        variables = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in f.items() if k in contrato.VARIABLES}
        eps.append(contrato.Epicrisis(id_epicrisis=f"AZAR-{i:03d}", texto=f["text"], variables=variables))
    return int(semilla), eps


# ---------------------------------------------------------------- ERSP inventados para la Matriz
# (Id. del Anexo N.° 02, proceso del num. 19.6, servicio, peso relativo de aparición)
ERSP_DEMO = [
    (202, "Hospitalización", "Medicina Interna", 6), (2017, "Hospitalización", "Medicina Interna", 5),
    (2018, "Hospitalización", "Medicina Interna", 2), (601, "Hospitalización", "Unidad de Cuidados Intensivos", 3),
    (607, "Hospitalización", "Unidad de Cuidados Intensivos", 2), (206, "Hospitalización", "Medicina Interna", 4),
    (7021, "Hospitalización", "Medicina Interna", 3), (705, "Hospitalización", "Cardiología", 2),
    (604, "Quirúrgica", "Cirugía General", 4), (8018, "Quirúrgica", "Cirugía General", 2),
    (8016, "Quirúrgica", "Cirugía de Tórax", 1), (202, "Quirúrgica", "Traumatología", 2),
    (202, "Emergencia", "Emergencia", 3), (7021, "Emergencia", "Emergencia", 2), (402, "Emergencia", "Emergencia", 2),
    (705, "Ambulatorio", "Consulta Externa", 2),
]


def ersp_demo(fecha_referencia, n=48, semilla=SEMILLA):
    """ERSP confirmados inventados, con fechas dentro de los 178 días que terminan en la fecha de referencia. Cada uno de
    los 16 grupos tiene al menos un ERSP: los de índice par, uno en los 14 días que terminan en esa fecha, para que la
    Matriz tenga filas; los de índice impar, uno fuera del periodo de corte. El resto se sortea por peso, fuera del
    periodo de corte."""
    rng = np.random.default_rng(semilla)
    fin = pd.Timestamp(fecha_referencia).normalize()
    pesos = np.array([g[3] for g in ERSP_DEMO], dtype=float)
    filas = []
    for k, (id_ev, proceso, servicio, _) in enumerate(ERSP_DEMO):     # un ERSP por grupo
        dias = int(rng.integers(0, 14)) if k % 2 == 0 else int(rng.integers(15, 178))
        filas.append((id_ev, proceso, servicio, fin - pd.Timedelta(days=dias)))
    for _ in range(n - len(filas)):
        id_ev, proceso, servicio, _ = ERSP_DEMO[int(rng.choice(len(ERSP_DEMO), p=pesos / pesos.sum()))]
        filas.append((id_ev, proceso, servicio, fin - pd.Timedelta(days=int(rng.integers(15, 178)))))
    return pd.DataFrame(filas, columns=["id_ev", "proceso", "servicio", "fecha"])


# ---------------------------------------------------------------- historial inventado de 24 meses (ciclo completo)
# (Id. del Anexo N.° 02, proceso del num. 19.6, servicio, ERSP por mes al inicio y al final de la serie, mes desde el
# final en que deja de aparecer o None, y si debe tener un caso en los últimos 14 días para que la Matriz tenga filas)
HISTORIAL_DEMO = [
    (202, "Hospitalización", "TRAUMATOLOGÍA", 1.0, 6.0, None, True),            # en aumento, plan en ejecución
    (2017, "Hospitalización", "MEDICINA", 2.4, 1.6, 13, False),                 # se gestionó y dejó de aparecer
    (206, "Hospitalización", "MEDICINA", 1.4, 1.6, None, True),                 # se gestionó y sigue apareciendo
    (601, "Hospitalización", "UNIDAD DE CUIDADOS INTENSIVOS", 1.0, 1.8, None, True),   # persiste sin plan
    (604, "Quirúrgica", "CIRUGÍA GENERAL", 1.2, 1.0, 7, False),                 # se gestionó y dejó de aparecer
    (7021, "Hospitalización", "CARDIOLOGÍA", 0.5, 3.0, None, True),             # en aumento
    (705, "Hospitalización", "MEDICINA", 0.4, 0.5, None, False),
    (8018, "Quirúrgica", "CIRUGÍA CARDIOVASCULAR", 0.8, 0.8, None, True),       # plan vencido sin cerrar
    (607, "Hospitalización", "UNIDAD DE CUIDADOS INTENSIVOS", 2.2, 0.4, None, False),  # en descenso
    (402, "Emergencia", "EMERGENCIA", 0.6, 0.6, None, True),
]
# (Id., proceso, servicio, nivel, meses atrás del plan, estado, meses atrás del cierre o None, actividades)
PLANES_DEMO = [
    (2017, "Hospitalización", "MEDICINA", "II", 14, "gestionado", 11.5, [
        ("Implementar la escala de Braden al ingreso y cada 72 horas", "Registro en la hoja de enfermería", "Jefatura de Enfermería de Medicina", "Sala de hospitalización de Medicina", "Detectar a tiempo el riesgo de UPP", 0),
        ("Instalar colchones de presión alterna en las camas de alto riesgo", "Requerimiento a Logística", "Jefatura del Servicio de Medicina", "Sala de hospitalización de Medicina", "Reducir la presión sostenida", 4800),
        ("Capacitar al personal en cambios posturales cada 2 horas", "Taller práctico de 2 horas", "Oficina de Calidad", "Aula del hospital", "Estandarizar el cuidado", 300)]),
    (206, "Hospitalización", "MEDICINA", "I", 10, "gestionado", 8, [
        ("Rotular la fecha de inserción de cada vía periférica", "Etiqueta en el apósito", "Enfermera de turno", "Sala de Medicina", "Cambiar la vía a tiempo", 120),
        ("Supervisar la escala de flebitis en cada turno", "Lista de verificación", "Jefatura de Enfermería de Medicina", "Sala de Medicina", "Detectar la flebitis temprana", 0)]),
    (604, "Quirúrgica", "CIRUGÍA GENERAL", "II", 9, "gestionado", 6.2, [
        ("Aplicar la profilaxis antibiótica en los 60 minutos previos a la incisión", "Lista de verificación de cirugía segura", "Jefatura de Cirugía General", "Sala de operaciones", "Prevenir la infección del sitio quirúrgico", 0),
        ("Estandarizar la curación de la herida operatoria", "Protocolo y capacitación", "Enfermería de Cirugía", "Hospitalización de Cirugía", "Prevenir la infección del sitio quirúrgico", 500)]),
    (8018, "Quirúrgica", "CIRUGÍA CARDIOVASCULAR", "I", 3.5, "en_ejecucion", None, [
        ("Revisar el protocolo de suspensión de anticoagulantes antes de la cirugía", "Reunión del servicio", "Jefatura de Cirugía Cardiovascular", "Servicio de Cirugía Cardiovascular", "Reducir el sangrado posoperatorio", 0)]),
    (202, "Hospitalización", "TRAUMATOLOGÍA", "III", 0.7, "en_ejecucion", None, [
        ("Evaluar el riesgo de caída con la escala de Morse al ingreso", "Registro en la historia clínica", "Jefatura de Enfermería de Traumatología", "Hospitalización de Traumatología", "Identificar a los pacientes de riesgo", 0),
        ("Instalar barandas y timbres al alcance en todas las camas", "Requerimiento a Ingeniería Hospitalaria", "Dirección", "Hospitalización de Traumatología", "Evitar las caídas de la cama", 9500),
        ("Acompañar al paciente de riesgo al baño", "Indicación en el plan de cuidados", "Enfermera de turno", "Hospitalización de Traumatología", "Evitar las caídas al deambular", 0)]),
]


def historial_demo(fecha_referencia, meses=24, semilla=SEMILLA):
    """ERSP confirmados inventados de los últimos `meses` meses y planes de acción inventados, para mostrar el ciclo
    completo: tendencia, persistencia por trimestre y verificación de los planes. Devuelve (eventos, planes)."""
    rng = np.random.default_rng(semilla)
    ref = pd.Timestamp(fecha_referencia).normalize()
    inicio = (ref - pd.DateOffset(months=meses)).normalize()
    filas = []
    for id_ev, proceso, servicio, tasa_ini, tasa_fin, deja, reciente in HISTORIAL_DEMO:
        for k in range(meses + 1):
            mes_ini = inicio + pd.DateOffset(months=k)
            if mes_ini > ref:
                break
            hasta = min(mes_ini + pd.DateOffset(months=1) - pd.Timedelta(days=1), ref)
            if deja is not None and mes_ini > ref - pd.DateOffset(months=deja):
                continue
            frac = k / meses
            tasa = tasa_ini * (tasa_fin / tasa_ini) ** frac if tasa_ini > 0 else tasa_fin
            dias = (hasta - mes_ini).days + 1
            for _ in range(int(rng.poisson(tasa * dias / 30.4))):
                filas.append((id_ev, proceso, servicio, mes_ini + pd.Timedelta(days=int(rng.integers(0, dias)))))
        if reciente:
            filas.append((id_ev, proceso, servicio, ref - pd.Timedelta(days=int(rng.integers(0, 14)))))
    eventos = pd.DataFrame(filas, columns=["id_ev", "proceso", "servicio", "fecha"]).sort_values("fecha").reset_index(drop=True)
    planes = []
    for id_ev, proceso, servicio, nivel, atras, estado, cierre, acts in PLANES_DEMO:
        fecha_plan = (ref - pd.Timedelta(days=int(atras * 30.4))).date()
        fecha_corte = (pd.Timestamp(fecha_plan) - pd.Timedelta(days=5)).date()
        plan = {"id_ev": id_ev, "proceso": proceso, "servicio": servicio, "nivel": nivel,
                "responsable": gemses.RESPONSABLE[nivel], "comite": gemses.comite(nivel, "III"),
                "fecha_corte": fecha_corte.isoformat(), "fecha_plan": fecha_plan.isoformat(),
                "limite_plan": ciclo.limite_plan(fecha_corte).isoformat(),
                "limite_ejecucion": ciclo.limite_ejecucion(fecha_plan, nivel).isoformat(),
                "objetivo": "Reducir la frecuencia del evento en el servicio", "indicador": "ERSP confirmados por trimestre",
                "basal": "ERSP del trimestre previo al plan", "meta": "Cero ERSP en el trimestre siguiente al cierre",
                "estado": estado}
        if cierre is not None:
            plan["fecha_cierre"] = (ref - pd.Timedelta(days=int(cierre * 30.4))).date().isoformat()
            plan["sustento"] = "Verificación inventada para la demostración: actividades ejecutadas según el acta del comité."
        fin = pd.Timestamp(plan["limite_ejecucion"])
        actividades = []
        for i, (que, como, quien, donde, porque, costo) in enumerate(acts):
            avance = 100 if estado == "gestionado" else (60 if id_ev == 8018 else [40, 10, 0][i % 3])
            actividades.append({"que": que, "como": como, "quien": quien, "inicio": fecha_plan.isoformat(),
                                "fin": (fin - pd.Timedelta(days=7 * (len(acts) - i))).date().isoformat(), "donde": donde,
                                "porque": porque, "costo": costo, "avance": avance})
        planes.append((plan, actividades))
    return eventos, planes


def tabla_demo():
    """Las 10 historias clínicas inventadas de ejemplo (prototipo/datos_demo/epicrisis_demo.csv).

    El modelo usa el largo del texto, y git escribe los saltos de línea del archivo con dos caracteres en Windows y con uno en
    Linux. Aquí van siempre con dos, para que cada historia tenga el mismo puntaje en cualquier computadora."""
    t = pd.read_csv(Path(__file__).resolve().parent / "datos_demo" / "epicrisis_demo.csv", dtype=str, keep_default_na=False)
    t["texto"] = t.texto.str.replace("\r\n", "\n", regex=False).str.replace("\n", "\r\n", regex=False)
    return t


def main():
    d = generar_epicrisis()
    ruta = ruta_modelo_demo()
    print(f"Entrenando el modelo de demostración con {len(d)} historias clínicas inventadas ({int(d.y.sum())} con evento) ...",
          flush=True)
    ficha = entrenar(d.drop(columns=["y", "id_ev"]), d.y.values, ruta, "demostracion",
                     {"datos": "historias clínicas inventadas por plantillas (prototipo/modelo_demo.py)", "semilla": SEMILLA},
                     idioma=IDIOMA)
    print(f"Listo: {ruta}\n  SHA-256: {ficha['sha256']}")
    ficha2 = anexo02_texto.entrenar(d.text, d.id_ev, anexo02_texto.ruta_companero(ruta), ficha["sha256"], idioma=IDIOMA)
    print(f"Modelo del Id. de Evento (Anexo N.° 02): {len(ficha2['clases'])} eventos\n  SHA-256: {ficha2['sha256']}")


if __name__ == "__main__":
    main()
