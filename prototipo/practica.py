# -*- coding: utf-8 -*-
"""
HISTORIAS DE PRÁCTICA para mostrar el aprendizaje por tandas (prototipo/aprendizaje.py). Son historias clínicas
INVENTADAS, con la misma plantilla de prototipo/modelo_demo.py y dos dificultades que el modelo inicial no conoce:

  - lo que el paciente ya trae al ingreso: una condición con las mismas palabras de un evento adverso, pero ocurrida antes
    de la hospitalización. No es un evento de esa hospitalización (criterio C1 del manual de anotación), y el modelo
    inicial la confunde con uno;
  - eventos escritos con otras palabras, que el modelo inicial puede dejar sin marcar.

Cada dificultad tiene dos juegos de frases sin ninguna en común: “tanda”, para las historias que se validan, y “comparacion”,
para el conjunto reservado con el que se comparan las versiones. Las frases son distintas, pero comparten palabras y la misma
plantilla. Los demás eventos usan, en los dos juegos, las frases del modelo inicial. Por ello, la comparación no prueba que el
modelo acierte con textos distintos. La etiqueta inventada no se guarda en la base: se vuelve a calcular con la semilla que
lleva el identificador (PRAC-<semilla>-001).
"""
import re

import numpy as np
import pandas as pd

from . import contrato, modelo_demo

JUEGOS = ("tanda", "comparacion")
PREFIJO = "PRAC"
N_TANDA = 60                    # historias de cada carga de práctica
SEMILLA_TANDA = 1000            # la tanda 1 usa la semilla 1001; la 2, la 1002. Así, la demostración se repite igual
N_COMPARACION = 400             # historias reservadas para comparar versiones
SEMILLA_COMPARACION = 20261225  # fija: todas las versiones se comparan con las mismas historias
P_AL_INGRESO_SIN_EVENTO = 0.7   # historias sin evento que traen una condición presente al ingreso
P_AL_INGRESO_CON_EVENTO = 0.3   # historias con evento que además traen otra condición presente al ingreso
P_OTRAS_PALABRAS = 0.3          # historias con evento cuyo evento está escrito con otras palabras
FRACTURAS = ["muñeca derecha", "huesos propios de la nariz", "costilla"]

# Condición presente al ingreso: (Id. de Evento con el que se confunde, frase)
AL_INGRESO = {
    "tanda": [
        (601, "Ingresó trasladado de otro establecimiento con una bacteriemia asociada al catéter venoso central, que ya recibía tratamiento con {abx}."),
        (601, "Llegó con una infección del torrente sanguíneo asociada al catéter de hemodiálisis, diagnosticada en otro hospital antes del ingreso."),
        (202, "Antes del ingreso sufrió una caída en su domicilio, con una fractura de {fx} que ya estaba inmovilizada a su llegada."),
        (202, "Ingresó con una fractura de {fx} por una caída en la calle ocurrida días antes."),
        (7021, "Antes del ingreso presentó en su domicilio una reacción alérgica a {drug}, con urticaria generalizada, que ya había cedido a su llegada."),
        (7021, "Ingresó con una lesión renal aguda por vancomicina indicada en otro establecimiento; la creatinina ya estaba en descenso a su llegada."),
        (604, "Ingresó con una infección superficial del sitio quirúrgico de una cirugía realizada el mes anterior en otro hospital."),
        (604, "Llegó con la herida de una operación previa eritematosa y con secreción purulenta, presente desde antes del ingreso."),
        (2017, "Ingresó con una úlcera por presión estadio II en el sacro, adquirida en su domicilio."),
        (2017, "A su llegada, el examen de la piel mostró una lesión por presión estadio II en el talón, presente desde antes del ingreso."),
        (2018, "Ingresó con una úlcera por presión estadio III en el sacro, adquirida en la casa de reposo donde reside."),
        (2018, "Llegó con una úlcera por presión estadio III en el talón, de varias semanas de evolución, presente desde antes del ingreso."),
        (607, "Ingresó trasladado con una neumonía intrahospitalaria diagnosticada en otro hospital, con tratamiento antibiótico desde antes del ingreso."),
        (607, "Llegó de otro establecimiento con una neumonía asociada al ventilador, ya en tratamiento con {abx}."),
        (8016, "Ingresó trasladado con un tubo de tórax por un neumotórax iatrogénico producido en otro establecimiento."),
        (8016, "Llegó con un neumotórax posterior a una toracocentesis realizada en otro hospital antes del ingreso."),
        (8018, "Antes del ingreso, en otro establecimiento, presentó un sangrado después de {proc} que requirió la transfusión de {n} unidades de paquete globular."),
        (8018, "Llegó trasladado por un sangrado activo después de {proc}, atendido en otro hospital antes del ingreso."),
        (602, "Ingresó con una infección del tracto urinario asociada a la sonda vesical que portaba en su domicilio."),
        (602, "Llegó de una casa de reposo con una infección urinaria asociada al catéter urinario, presente desde antes del ingreso."),
        (705, "Antes del ingreso tomó por error en su domicilio una dosis doble de {drug2}, con {efecto} que ya había cedido a su llegada."),
        (705, "Ingresó después de recibir dos veces la misma dosis de {drug2} en otro establecimiento, lo que produjo {efecto}."),
        (206, "Ingresó con flebitis en el antebrazo por una vía periférica colocada en otro establecimiento."),
        (206, "Llegó con eritema y un cordón palpable en el sitio de una vía anterior, una flebitis presente desde antes del ingreso."),
        (402, "Ingresó con edema del dorso de la mano por una infusión que se extravasó en otro establecimiento."),
        (402, "Llegó con dolor del antebrazo por la extravasación de una vía periférica, ocurrida antes del ingreso."),
    ],
    "comparacion": [
        (601, "Fue referido de otro hospital con diagnóstico de infección del torrente sanguíneo asociada al catéter venoso central, en tratamiento desde hacía una semana."),
        (202, "Refiere una caída en su casa dos días antes de acudir a emergencia, con fractura de {fx}."),
        (7021, "Tres días antes de acudir presentó en casa una reacción alérgica a {drug} con urticaria; al ingreso ya no tenía lesiones."),
        (604, "Fue operado el mes previo en otro hospital y al ingreso ya tenía secreción purulenta en la herida, compatible con infección superficial del sitio quirúrgico."),
        (2017, "En la evaluación de ingreso, enfermería registró una úlcera por presión estadio II en el sacro, previa a la hospitalización."),
        (2018, "En la evaluación de ingreso, enfermería registró una úlcera por presión estadio III en el talón, previa a la hospitalización."),
        (607, "Fue referido de otro hospital con una neumonía intrahospitalaria, en su quinto día de antibióticos al ingreso."),
        (8016, "Fue referido con un tubo de tórax colocado en otro hospital por un neumotórax después de una toracocentesis."),
        (8018, "Fue referido por un sangrado después de {proc}, ocurrido en otro hospital el día previo, que requirió transfusión."),
        (602, "Usa sonda vesical permanente en casa y al ingreso ya tenía una infección del tracto urinario asociada a la sonda."),
        (705, "El día previo tomó por error en casa una dosis doble de {drug2}, con {efecto}, por lo que acudió a emergencia."),
        (206, "Al ingreso ya tenía flebitis en el brazo por una vía colocada en otro hospital."),
        (402, "Al ingreso ya tenía edema del antebrazo por la extravasación de una infusión aplicada en otro hospital."),
    ],
}

# Evento ocurrido en la hospitalización, escrito con otras palabras que las de prototipo/modelo_demo.py
OTRAS_PALABRAS = {
    "tanda": [
        (202, "En la madrugada del día {d} el personal lo halló tendido junto a la cama, con dolor intenso y deformidad; la placa confirmó la rotura de {fx}."),
        (2017, "En el cuidado diario se notó una escara superficial nueva en la espalda baja, que no estaba en la valoración inicial."),
        (206, "La vena canalizada en el servicio se puso roja, dura y dolorosa, y hubo que cambiar el acceso."),
        (402, "El suero se salió de la vena durante la noche y el brazo amaneció hinchado y tenso."),
        (7021, "A los minutos de iniciar {drug} se llenó de ronchas y le faltó el aire; se detuvo el medicamento."),
        (705, "Por un error en la transcripción se le aplicó el doble de lo indicado de {drug2}, y tuvo {efecto}."),
    ],
    "comparacion": [
        (202, "El día {d} se deslizó de la silla de ruedas en el servicio y se rompió {fx_el}."),
        (2017, "Al movilizarlo, enfermería notó una escara nueva sobre el hueso sacro, que no estaba en la valoración inicial."),
        (206, "La vena del antebrazo canalizada en el servicio amaneció dura, roja y dolorosa, y se cambió el acceso."),
        (402, "Durante el turno noche el suero se salió de la vena y la mano quedó hinchada."),
        (7021, "Al poco tiempo de recibir {drug} en el servicio tuvo ronchas y falta de aire, y se detuvo el medicamento."),
        (705, "Se le aplicó el doble de lo indicado de {drug2} por una transcripción equivocada, y tuvo {efecto}."),
    ],
}
_FX_CON_ARTICULO = {"muñeca derecha": "la muñeca derecha", "huesos propios de la nariz": "la nariz", "costilla": "una costilla"}


def _rellenar(rng, frase):
    fx = str(rng.choice(FRACTURAS))
    r = {k: str(rng.choice(v)) for k, v in modelo_demo.RELLENO.items() if k != "fx"}
    drug2, efecto, antidoto = modelo_demo.ERROR_DOSIS[int(rng.integers(len(modelo_demo.ERROR_DOSIS)))]
    return frase.format(d=int(rng.integers(2, 9)), fx=fx, fx_el=_FX_CON_ARTICULO[fx], drug2=drug2, efecto=efecto, antidoto=antidoto, **r)


def _al_final_del_parrafo(texto, titulo, frase):
    """Agrega la frase al final del párrafo que empieza con el título."""
    i = texto.index(titulo)
    j = texto.index("\n\n", i)
    return f"{texto[:j]} {frase}{texto[j:]}"


def historias(n, semilla, juego="tanda"):
    """Tabla de historias inventadas de práctica, con las columnas de modelo_demo.generar_epicrisis (texto, variables, la
    etiqueta inventada y, y los Id. de Evento) y dos más: “dificultad” e “id_previo”, el Id. con el que se confunde la
    condición presente al ingreso (0 si no trae ninguna)."""
    if juego not in JUEGOS:
        raise ValueError(f"El juego de frases es uno de {JUEGOS}.")
    d = modelo_demo.generar_epicrisis(n, int(semilla))
    rng = np.random.default_rng([int(semilla), JUEGOS.index(juego) + 1])
    filas = []
    for f in d.to_dict("records"):
        texto, y, ids, dif, id_previo = f["text"], int(f["y"]), f["id_ev"], [], 0
        if y and rng.random() < P_OTRAS_PALABRAS:              # el evento de la plantilla se cambia por otro, con otras palabras
            for _, frases in modelo_demo.EVENTOS:
                for frase in frases:
                    texto = re.sub(r" ?" + re.sub(r"\\\{\w+\\\}", ".+?", re.escape(frase)), "", texto)
            id_ev, frase = OTRAS_PALABRAS[juego][int(rng.integers(len(OTRAS_PALABRAS[juego])))]
            texto = _al_final_del_parrafo(texto, "Evolución en la hospitalización:", _rellenar(rng, frase))
            ids, dif = str(id_ev), ["otras palabras"]
        if rng.random() < (P_AL_INGRESO_CON_EVENTO if y else P_AL_INGRESO_SIN_EVENTO):
            propios = {int(x) for x in ids.split(";") if x}
            caben = [(i, fr) for i, fr in AL_INGRESO[juego] if i not in propios
                     and not (i == 604 and f["servicio_quirurgico"]) and not (i == 607 and "eumonía" in texto)]
            id_previo, frase = caben[int(rng.integers(len(caben)))]
            texto = _al_final_del_parrafo(texto, "Enfermedad actual:", _rellenar(rng, frase))
            dif.append("presente al ingreso")
        filas.append({**f, "text": texto, "y": y, "id_ev": ids, "dificultad": " y ".join(dif) or "ninguna", "id_previo": id_previo})
    return pd.DataFrame(filas)


def tanda(numero):
    """Tanda de práctica: {identificador: (epicrisis del contrato, Id. de sus eventos, Id. de la condición previa)}."""
    semilla = SEMILLA_TANDA + int(numero)
    salida = {}
    for i, f in enumerate(historias(N_TANDA, semilla).to_dict("records"), start=1):
        variables = {k: (None if contrato.vacio(f[k]) else f[k]) for k in contrato.VARIABLES}
        ep = contrato.Epicrisis(id_epicrisis=f"{PREFIJO}-{semilla}-{i:03d}", texto=f["text"], variables=variables)
        salida[ep.id_epicrisis] = (ep, [int(x) for x in f["id_ev"].split(";") if x], int(f["id_previo"]))
    return salida


def numero_de(id_epicrisis):
    """Número de tanda de un identificador de práctica, o None si no lo es."""
    m = re.fullmatch(PREFIJO + r"-(\d+)-\d{3}", str(id_epicrisis or ""))
    return int(m.group(1)) - SEMILLA_TANDA if m else None
