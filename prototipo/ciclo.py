# -*- coding: utf-8 -*-
"""
CICLO DE GESTIÓN de los ERSP confirmados: gestionar (plan de acción y plazos), verificar si el evento reaparece y
proyectar la tendencia.

Gestionar. Directiva N.° 7-OGCyH-ESSALUD-2020 V.01, edición 2021:
  num. 21.3 (p. 22)  el comité elabora el Plan de Acción (Anexo N.° 04) “dentro de los 10 días hábiles desde el periodo
                     de corte de los grupos de ERSP”;
  num. 21.5 (p. 22)  lo registra “especificando actividades, responsables y plazos”;
  num. 21.6 (p. 23)  plazos de ejecución por nivel de gestión: “Nivel I: Servicio: ≤ 2 meses”, “Nivel II: Departamento:
                     ≤ 3 meses” y “Nivel III: Dirección: ≤ 4 meses”;
  num. 21.8 (p. 23)  concluido el plazo, el comité verifica la ejecución, adjunta el sustento y el grupo figura como
                     “Gestionado”.
  El Anexo N.° 04 (p. 40) es el formato 5W2H: qué, cómo, quién, cuándo (inicio y fin), dónde, por qué, cuánto (costo)
  y % completo, con objetivo, meta, indicador, basal y situación actual.
  Decisiones del sistema donde la Directiva no fija el detalle: los días hábiles se cuentan de lunes a viernes, sin los
  feriados, que el sistema no tiene cargados; el plazo de ejecución se cuenta desde la fecha de registro del plan, porque
  el num. 21.6 no dice desde cuándo.

Verificar. La Directiva pide verificar la ejecución de las acciones (num. 21.8). Además, el sistema verifica el
resultado con esta regla de gestión, pedida por Carlos Pérez el 11-12-2026: si el evento (mismo Id. de Evento en el mismo
servicio o proceso) vuelve a aparecer en el trimestre siguiente, la gestión no fue efectiva.

Proyectar. Tendencia de los ERSP confirmados por mes con una regresión de Poisson sobre el tiempo (log μ = a + b·t),
con sobredispersión estimada (cuasi-Poisson), y proyección a 3, 6 y 12 meses por simulación. La proyección es el
escenario sin intervención: supone que la tendencia observada continúa igual.
"""
import math

import numpy as np
import pandas as pd

DIAS_HABILES_PLAN = 10                        # num. 21.3
MESES_EJECUCION = {"I": 2, "II": 3, "III": 4}  # num. 21.6
INSTANCIA = {"I": "Servicio", "II": "Departamento", "III": "Dirección"}   # num. 21.6
HORIZONTES = (3, 6, 12)
MIN_MESES = 6          # con menos meses completos no se proyecta
MIN_EVENTOS = 8        # ni con menos de 8 ERSP en la serie
MIN_MESES_CON_CASOS = 3   # ni si los ERSP caen en menos de 3 meses distintos (la tendencia quedaría sin apoyo)
CAMBIO_ANUAL_MAX = 10     # ni si la tendencia ajustada multiplica o divide los ERSP por más de 10 en un año
DIAS_AVISO = 15        # “por vencer”: quedan 15 días o menos


# ---------------------------------------------------------------- gestionar: plazos
def limite_plan(fecha_corte):
    """num. 21.3: el décimo día hábil (lunes a viernes) después del corte. Un corte en sábado o domingo cuenta desde el
    lunes siguiente, igual que uno del viernes anterior. Los feriados no se descuentan."""
    d = np.datetime64(pd.Timestamp(fecha_corte).date(), "D")
    return pd.Timestamp(np.busday_offset(d, DIAS_HABILES_PLAN, roll="preceding")).date()


def limite_ejecucion(fecha_plan, nivel):
    """num. 21.6: 2, 3 o 4 meses según el nivel, contados desde la fecha de registro del plan."""
    return (pd.Timestamp(fecha_plan) + pd.DateOffset(months=MESES_EJECUCION[nivel])).date()


def semaforo(plan, hoy):
    """Estado del plazo de un plan: Gestionado, Vencido, Por vencer o En plazo."""
    if plan["estado"] == "gestionado":
        return "Gestionado"
    dias = (pd.Timestamp(plan["limite_ejecucion"]) - pd.Timestamp(hoy)).days
    if dias < 0:
        return "Vencido"
    return "Por vencer" if dias <= DIAS_AVISO else "En plazo"


# ---------------------------------------------------------------- verificar
def _prep(ev):
    ev = ev.copy()
    ev["fecha"] = pd.to_datetime(ev.fecha)
    ev["id_ev"] = ev.id_ev.astype(int)
    if "servicio" in ev.columns:          # “Medicina” y “MEDICINA” son el mismo servicio en todas las vistas
        ev["servicio"] = ev.servicio.astype("string").str.strip().str.upper()
    return ev


def _mascara(ev, id_ev, proceso=None, servicio=None):
    m = ev.id_ev == int(id_ev)
    if proceso:
        m &= ev.proceso == proceso
    if servicio:
        m &= ev.servicio.astype("string").str.strip().str.upper() == str(servicio).strip().upper()
    return m


def persistencia(ev, hoy, claves=("id_ev", "servicio"), n_trimestres=6):
    """ERSP confirmados por grupo y trimestre calendario, y estado según la regla de reaparición.

    Devuelve (tabla, trimestres). El último trimestre completo es el anterior al de “hoy”; el trimestre en curso se
    muestra aparte y no decide el estado. Estados:
      Persiste           el evento aparece en el último trimestre completo y también en el anterior (no se gestionó);
      Apareció           aparece en el último trimestre completo y no en el anterior;
      No reapareció      aparece en el anterior y no en el último trimestre completo;
      Sin casos recientes ninguno de los dos.
    """
    claves = list(claves)
    actual = pd.Period(pd.Timestamp(hoy), "Q")
    trimestres = [actual - k for k in range(n_trimestres, 0, -1)]
    if ev.empty:
        return pd.DataFrame(columns=claves + [str(q) for q in trimestres] + ["en_curso", "racha", "estado"]), trimestres
    ev = _prep(ev)
    ev["trimestre"] = ev.fecha.dt.to_period("Q")
    t = ev[ev.trimestre >= trimestres[0]].pivot_table(index=claves, columns="trimestre", values="fecha", aggfunc="count",
                                                      fill_value=0)
    for q in trimestres + [actual]:
        if q not in t.columns:
            t[q] = 0
    t = t[trimestres + [actual]]
    completos = t[trimestres].values
    racha = []
    for fila in completos:
        n = 0
        for x in fila[::-1]:
            if x > 0:
                n += 1
            else:
                break
        racha.append(n)
    t["racha"] = racha
    ult, ant = trimestres[-1], trimestres[-2]

    def estado(f):
        if f[ult] > 0 and f[ant] > 0:
            return "Persiste"
        if f[ult] > 0:
            return "Apareció"
        if f[ant] > 0:
            return "No reapareció"
        return "Sin casos recientes"
    t["estado"] = t.apply(estado, axis=1)
    t = t.rename(columns={actual: "en_curso"}).reset_index()
    t.columns = [str(c) if isinstance(c, pd.Period) else c for c in t.columns]
    orden = {"Persiste": 0, "Apareció": 1, "No reapareció": 2, "Sin casos recientes": 3}
    t = t.sort_values(["estado", "racha"], key=lambda s: s.map(orden) if s.name == "estado" else -s).reset_index(drop=True)
    return t, trimestres


def verificar_planes(planes, ev, hoy):
    """Para cada plan, los ERSP del mismo grupo antes del plan y en los 3 meses siguientes a su cierre (o al vencimiento
    del plazo, si no se cerró), y el resultado de la verificación según la regla de reaparición."""
    if planes.empty:
        return planes.assign(antes=[], despues=[], ventana=[], resultado=[])
    hoy = pd.Timestamp(hoy)
    ev = _prep(ev) if not ev.empty else ev
    filas = []
    for p in planes.to_dict("records"):
        inicio = pd.Timestamp(p["fecha_plan"])
        ref = pd.Timestamp(p["fecha_cierre"]) if p["estado"] == "gestionado" and p.get("fecha_cierre") else pd.Timestamp(p["limite_ejecucion"])
        fin_ventana = ref + pd.DateOffset(months=3)
        m = _mascara(ev, p["id_ev"], p["proceso"], p.get("servicio")) if not ev.empty else None
        antes = int(((ev.fecha > inicio - pd.DateOffset(months=3)) & (ev.fecha <= inicio) & m).sum()) if m is not None else 0
        despues = int(((ev.fecha > ref) & (ev.fecha <= min(fin_ventana, hoy)) & m).sum()) if m is not None else 0
        if p["estado"] != "gestionado" and hoy <= ref:
            resultado = "En ejecución: aún no se verifica"
        elif p["estado"] != "gestionado":
            resultado = "Plazo vencido sin verificación de la ejecución (num. 21.8)"
        elif despues > 0:
            resultado = "No efectivo: el evento reapareció en el trimestre siguiente"
        elif hoy < fin_ventana:
            resultado = f"En observación hasta el {fin_ventana:%d/%m/%Y}: aún sin casos"
        else:
            resultado = "Efectivo: no reapareció en el trimestre siguiente"
        filas.append(p | {"antes": antes, "despues": despues, "ventana": f"{ref:%d/%m/%Y} al {fin_ventana:%d/%m/%Y}",
                          "resultado": resultado})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- tendencia y proyección
def serie_mensual(ev, hoy, meses=24, id_ev=None, proceso=None, servicio=None):
    """ERSP confirmados por mes calendario completo (sin el mes en curso), en los últimos `meses` meses."""
    fin = pd.Period(pd.Timestamp(hoy), "M") - 1
    idx = pd.period_range(fin - (meses - 1), fin, freq="M")
    if ev.empty:
        return pd.Series(0, index=idx, dtype=int)
    ev = _prep(ev)
    if id_ev is not None:
        ev = ev[_mascara(ev, id_ev, proceso, servicio)]
    c = ev.fecha.dt.to_period("M").value_counts()
    s = pd.Series(0, index=idx, dtype=int)
    comunes = c.index.intersection(idx)
    s.loc[comunes] = c.loc[comunes].values
    primero = ev.fecha.min().to_period("M") if len(ev) else None
    if primero is not None and primero > idx[0]:            # la serie empieza en el primer mes con registro
        s = s[s.index >= primero]
    return s


def _poisson(y, t):
    """Regresión de Poisson log μ = a + b·t por mínimos cuadrados reponderados. Devuelve (beta, covarianza, phi)."""
    X = np.column_stack([np.ones_like(t), t])
    beta = np.array([math.log(max(y.mean(), 0.1)), 0.0])
    for _ in range(100):
        eta = np.clip(X @ beta, -30, 30)
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        W = mu
        nuevo = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        if np.max(np.abs(nuevo - beta)) < 1e-9:
            beta = nuevo
            break
        beta = nuevo
    mu = np.exp(np.clip(X @ beta, -30, 30))
    phi = max(1.0, float(np.sum((y - mu) ** 2 / mu) / max(len(y) - 2, 1)))   # cuasi-Poisson
    cov = np.linalg.inv(X.T @ (mu[:, None] * X)) * phi
    return beta, cov, phi


def proyectar(serie, horizontes=HORIZONTES, n_sim=4000, semilla=42):
    """Tendencia y proyección sin intervención. Devuelve un dict; con datos insuficientes, {"suficiente": False, ...}."""
    y = serie.values.astype(float)
    base = {"suficiente": False, "meses": len(y), "eventos": int(y.sum())}
    if len(y) < MIN_MESES or y.sum() < MIN_EVENTOS or (y > 0).sum() < MIN_MESES_CON_CASOS:
        return base | {"motivo": f"Se necesitan al menos {MIN_MESES} meses completos, {MIN_EVENTOS} ERSP y "
                                 f"{MIN_MESES_CON_CASOS} meses con algún ERSP para proyectar."}
    t = np.arange(len(y), dtype=float)
    centro = t.mean()
    try:
        beta, cov, phi = _poisson(y, t - centro)
        se_b = math.sqrt(cov[1, 1])
    except (np.linalg.LinAlgError, ValueError, OverflowError):
        return base | {"motivo": "La serie no permite ajustar una tendencia."}
    if not (np.all(np.isfinite(beta)) and math.isfinite(se_b)) or abs(12 * beta[1]) > math.log(CAMBIO_ANUAL_MAX):
        return base | {"motivo": f"Los ERSP se concentran en pocos meses: la tendencia cambiaría más de {CAMBIO_ANUAL_MAX} "
                                 "veces en un año, y con tan pocos casos una proyección así no es estable."}
    z = beta[1] / se_b if se_b > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    anual = math.exp(12 * beta[1]) - 1
    anual_li = math.exp(min(12 * (beta[1] - 1.96 * se_b), 50)) - 1
    anual_ls = math.exp(min(12 * (beta[1] + 1.96 * se_b), 50)) - 1
    if anual_li > 0:
        tendencia = "En aumento"
    elif anual_ls < 0:
        tendencia = "En descenso"
    else:
        tendencia = "Sin cambio claro"
    h_max = max(horizontes)
    tf = np.arange(len(y), len(y) + h_max, dtype=float) - centro
    rng = np.random.default_rng(semilla)
    betas = rng.multivariate_normal(beta, cov, size=n_sim)
    mu = np.exp(np.clip(betas[:, [0]] + betas[:, [1]] * tf[None, :], -30, 13))
    if phi > 1.05:
        r = mu / (phi - 1)
        sim = rng.negative_binomial(r, r / (r + mu))
    else:
        sim = rng.poisson(mu)
    media = np.exp(beta[0] + beta[1] * tf)
    meses_f = pd.period_range(serie.index[-1] + 1, periods=h_max, freq="M")
    mensual = pd.DataFrame({"mes": meses_f.astype(str), "esperado": media,
                            "li": np.percentile(sim, 2.5, axis=0), "ls": np.percentile(sim, 97.5, axis=0)})
    ajuste = pd.DataFrame({"mes": serie.index.astype(str), "observado": y,
                           "ajustado": np.exp(beta[0] + beta[1] * (t - centro))})
    ultimos12 = int(y[-12:].sum()) if len(y) >= 12 else None
    proy = []
    for h in horizontes:
        acum = sim[:, :h].sum(axis=1)
        proy.append({"horizonte": h, "esperado": float(media[:h].sum()), "li": float(np.percentile(acum, 2.5)),
                     "ls": float(np.percentile(acum, 97.5)), "mensual_al_final": float(media[h - 1])})
    return {"suficiente": True, "meses": len(y), "eventos": int(y.sum()), "tendencia": tendencia,
            "cambio_anual": anual, "cambio_anual_li": anual_li, "cambio_anual_ls": anual_ls, "p": p, "phi": phi,
            "ultimos12": ultimos12, "proyecciones": proy, "mensual": mensual, "ajuste": ajuste,
            "promedio_mensual": float(y.mean())}


def proyectar_por_evento(ev, hoy, meses=24, n_sim=2000):
    """Proyección sin intervención por Id. de Evento (los que tienen datos suficientes)."""
    if ev.empty:
        return pd.DataFrame()
    filas = []
    for id_ev in sorted(_prep(ev).id_ev.unique()):
        r = proyectar(serie_mensual(ev, hoy, meses, id_ev=id_ev), n_sim=n_sim)
        fila = {"id_ev": int(id_ev), "meses": r["meses"], "eventos": r["eventos"]}
        if r["suficiente"]:
            fila |= {"tendencia": r["tendencia"], "cambio_anual": r["cambio_anual"], "p": r["p"],
                     "ultimos12": r["ultimos12"]}
            for pr in r["proyecciones"]:
                h = pr["horizonte"]
                fila |= {f"p{h}": pr["esperado"], f"p{h}_li": pr["li"], f"p{h}_ls": pr["ls"]}
        else:
            fila["tendencia"] = "Datos insuficientes"
        filas.append(fila)
    return pd.DataFrame(filas)
