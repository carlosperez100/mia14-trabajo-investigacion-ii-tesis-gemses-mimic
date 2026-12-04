# -*- coding: utf-8 -*-
"""
SEMANA 12 · Sprint 5 (último sprint): análisis por subgrupos (slicing) del modelo y una mejora condicionada (E3).

Enunciado (Teachlr, «Entregable semana 12»): «Mejoras del modelo (último sprint)». En la clase del 27-11-2026 el docente propuso
el slicing del modelo o de los datos, es decir, revisar en qué subconjuntos falla el modelo. El diseño está en
config/semana12_subgrupos.yaml, escrito antes de calcular cualquier métrica por subgrupo.

  Referencia  D2 con A+B+C y la configuración actual (regresión logística liblinear, balanced, C 1.0; A y B 20 000/3; sublinear_tf).
              Se entrena en los 5 folds del proyecto y cada epicrisis de train recibe el puntaje del fold en que fue validación.
  Subgrupos   servicio al ingreso, grupo de edad, decil del largo de la nota, época de codificación (CIE-9 o CIE-10), sexo y
              paso por UCI; además, la familia del evento de las positivas, comparada con todas las negativas.
  E3          Solo si hay subgrupos o familias débiles: la misma referencia con peso 2 en las filas de entrenamiento de esos
              subgrupos y en las positivas de esas familias. Se decide con la regla de las semanas 7 y 8 en la PR-AUC global.

Datos y partición: los de src/experimentos_semana11.py (StratifiedGroupKFold(5, shuffle=True, random_state=42) por paciente en
train; entrenan las filas de D2; se evalúan las epicrisis de validación sin etiqueta dudosa). El test no se mide: sus filas se
cargan con el dataset y se descartan antes de cualquier cálculo. No se lee la revisión ciega.
Control: la referencia reproduce, fold por fold, la PR-AUC de la semana 11 (reportes/semana11_folds.csv).

Salidas: logs/analisis_subgrupos_semana12_<fecha>.log · reportes/semana12_subgrupos.csv · reportes/semana12_familias.csv ·
         reportes/semana12_folds.csv · reportes/semana12_resultados.json · reportes/figuras/fig_semana12_subgrupos.png ·
         reportes/figuras/fig_semana12_familias.png
Uso:  python src/analisis_subgrupos_semana12.py            (requiere la caché de python src/experimentos_hp.py --solo-conteos)
      python src/analisis_subgrupos_semana12.py --prueba   (un fold y una muestra de filas; escribe en data/interim/prueba_semana12)
Los puntajes fuera de fold se guardan en data/interim/semana12_oof_<modelo>.npz (fuera de git); al repetir la corrida con la misma
versión del script y la misma huella del diseño, se reutilizan.
De un grupo de valores pequeños que tampoco llega al mínimo para agrupar no se publica el número, y para que no salga por resta del
total se une a los no evaluables de su variable. La sensibilidad y la precisión no se publican si dejan deducir un conteo menor de 10
(regla de src/eda_variables.py).
"""
import hashlib
import json
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.stats import norm
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import experimentos_hp as hp
import variables_dominio
import variantes_datos as vd
from utils import INTERIM, PROCESSED, RAIZ, REPORTES, cargar_config, guardar_json, logger

ETAPA = "analisis_subgrupos_semana12"
VERSION = 1
CORTES_EDAD = [0, 44, 64, 79, 200]                     # los de src/he1_contraste.py (EDA, src/eda_variables.py)
ETIQUETAS_EDAD = ["18 a 44", "45 a 64", "65 a 79", "80 o más"]
MIN_CONTEO = 10                                        # conteos menores de 10 no se publican (src/eda_variables.py)
NOMBRE_FAMILIA = {"Medicacion": "Medicación", "Infeccion nosocomial": "Infección nosocomial",   # src/eda.py, NOMBRE_NAT
                  "Dispositivo medico": "Dispositivo médico", "Sistema/Organizacion": "Sistema/Organización"}
SIN_DATO, OTROS = "Sin dato", "Otros (agrupados)"
NOMBRES = {"servicio_ingreso": "Servicio al ingreso", "grupo_edad": "Grupo de edad", "decil_largo": "Decil del largo de la nota",
           "epoca": "Época de codificación", "sexo": "Sexo", "paso_por_uci": "Paso por UCI"}


# ---------------------------------------------------------------- métricas
def wilson(k, n, z=norm.ppf(0.975)):
    if n == 0:
        return None, None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(float(c - h), 4), round(float(c + h), 4)


def ic_roc_pacientes(y, p, g, B, semilla):
    """IC 95 % de percentiles de la ROC-AUC con B remuestreos de pacientes (un remuestreo con una sola clase se reemplaza)."""
    rng = np.random.default_rng(semilla)
    uniq, inv = np.unique(g, return_inverse=True)
    vals, sorteos = [], 0
    while len(vals) < B and sorteos < 2 * B:
        sorteos += 1
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
            continue
        vals.append(roc_auc_score(y, p, sample_weight=w))
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4), len(vals)


def medir(y, p, g, umbral, B, semilla):
    pos, det = y == 1, p >= umbral
    tp, fp, fn = int((pos & det).sum()), int((~pos & det).sum()), int((pos & ~det).sum())
    roc = float(roc_auc_score(y, p))
    lo, hi, nb = ic_roc_pacientes(y, p, g, B, semilla)
    r = {"epicrisis": int(len(y)), "positivas": int(pos.sum()), "prevalencia": round(float(pos.mean()), 4),
         "roc_auc": round(roc, 4), "roc_ic_inf": lo, "roc_ic_sup": hi, "remuestreos": nb,
         "pr_auc": round(float(average_precision_score(y, p)), 4),
         "sensibilidad": round(tp / int(pos.sum()), 4), "sens_ic": wilson(tp, int(pos.sum())),
         "precision": round(tp / int(det.sum()), 4) if det.sum() else None, "prec_ic": wilson(tp, int(det.sum()))}
    # la sensibilidad deja deducir VP y FN, y la precisión, VP y FP: no se publican si alguno es menor de MIN_CONTEO
    ocultas = []
    if min(tp, fn) < MIN_CONTEO:
        r["sensibilidad"], r["sens_ic"] = None, None
        ocultas.append("la sensibilidad")
    if min(tp, fp) < MIN_CONTEO:
        r["precision"], r["prec_ic"] = None, None
        ocultas.append("la precisión")
    r["no_publicadas"] = (f"se omite{'n' if len(ocultas) > 1 else ''} {' y '.join(ocultas)} para no dejar deducir un conteo menor de "
                          f"{MIN_CONTEO}") if ocultas else None
    return r


def por_subgrupos(var, y, p, g, M, umbral, B, semilla):
    """Métricas por valor de cada variable. De un no evaluable se publican el número de epicrisis y el motivo; los de menos de
    M['agrupar_si_tienen_menos_de'] se agrupan (regla de he1_enmienda_8)."""
    filas = []
    for nombre, v in var.items():
        agrupadas = 0
        for valor in sorted(pd.unique(v), key=lambda x: (isinstance(x, str), x)):
            m = v == valor
            n, npos = int(m.sum()), int(y[m].sum())
            if n >= M["epicrisis"] and min(npos, n - npos) >= M["por_clase"]:
                filas.append({"variable": nombre, "valor": str(valor), "evaluable": True,
                              **medir(y[m], p[m], g[m], umbral, B, semilla)})
            elif n < M["agrupar_si_tienen_menos_de"]:
                agrupadas += n
            else:
                motivo = f"menos de {M['epicrisis']} epicrisis" if n < M["epicrisis"] else f"menos de {M['por_clase']} en una clase"
                filas.append({"variable": nombre, "valor": str(valor), "evaluable": False, "epicrisis": n, "motivo": motivo})
        if agrupadas:
            minimo = M["agrupar_si_tienen_menos_de"]
            nombrados = [f for f in filas if f["variable"] == nombre and not f["evaluable"]]
            if agrupadas < minimo and nombrados:
                # si el grupo no llega al mínimo, su número saldría por resta del total; se une a los no evaluables de la variable
                for f in nombrados:
                    filas.remove(f)
                filas.append({"variable": nombre, "valor": " y ".join(f["valor"] for f in nombrados) + " y otros valores (agrupados)",
                              "evaluable": False, "epicrisis": agrupadas + sum(f["epicrisis"] for f in nombrados),
                              "motivo": f"menos de {M['epicrisis']} epicrisis cada uno; se agrupan para que no se deduzca el número "
                                        f"de los valores de menos de {minimo}"})
            else:
                filas.append({"variable": nombre, "valor": OTROS, "evaluable": False, **grupo(agrupadas, minimo, "epicrisis",
                              f"valores de menos de {minimo} epicrisis cada uno, agrupados")})
    return filas


def grupo(n, minimo, clave, motivo):
    """Fila del grupo de valores pequeños. Si el grupo tampoco llega al mínimo, su número no se publica (regla de datos y
    MIN_CELDA de src/eda_variables.py)."""
    if n >= minimo:
        return {clave: n, "motivo": motivo}
    return {clave: None, "motivo": f"{motivo}; el grupo suma menos de {minimo} y su número no se publica"}


def por_familias(fam_pos, y, p, g, minimo, agrupar, umbral, B, semilla):
    """Cada familia: sus positivas frente a todas las negativas evaluadas."""
    filas, agrupadas = [], 0
    neg = y == 0
    todas = sorted({f for fs in fam_pos for f in fs})
    for f in todas:
        tiene = np.array([f in fs for fs in fam_pos]) & (y == 1)
        n = int(tiene.sum())
        if n >= minimo:
            m = tiene | neg
            r = medir(y[m], p[m], g[m], umbral, B, semilla)
            filas.append({"familia": f, "evaluable": True, "positivas": n, "roc_auc": r["roc_auc"], "roc_ic_inf": r["roc_ic_inf"],
                          "roc_ic_sup": r["roc_ic_sup"], "sensibilidad": r["sensibilidad"], "sens_ic": r["sens_ic"]})
        elif n < agrupar:
            agrupadas += n
        else:
            filas.append({"familia": f, "evaluable": False, "positivas": n, "motivo": f"menos de {minimo} positivas"})
    if agrupadas:
        filas.append({"familia": OTROS, "evaluable": False, **grupo(agrupadas, agrupar, "positivas",
                                                                        f"familias de menos de {agrupar} positivas cada una, agrupadas")})
    return filas


# ---------------------------------------------------------------- figuras
def figura_subgrupos(tab, glob, ruta):
    t = tab[tab.evaluable].copy()
    t["etiqueta"] = t.variable.map(NOMBRES) + ": " + t.valor
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(t) + 1.2))
    col = np.where(t.debil, "#d62728", "#4a4a4a")
    yy = np.arange(len(t))
    ax.errorbar(t.roc_auc, yy, xerr=[t.roc_auc - t.roc_ic_inf, t.roc_ic_sup - t.roc_auc], fmt="none", ecolor=col, elinewidth=1.2)
    ax.scatter(t.roc_auc, yy, c=col, s=18, zorder=3)
    ax.axvline(glob, color="#1f77b4", linestyle="--", linewidth=1, label=f"ROC-AUC global {glob:.4f}")
    ax.set_yticks(yy)
    ax.set_yticklabels(t.etiqueta, fontsize=7)
    ax.set_xlabel("ROC-AUC con IC 95 % (200 remuestreos de pacientes); en rojo, subgrupo débil")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_familias(fam, glob, ruta):
    t = fam[fam.evaluable].sort_values("sensibilidad")
    fig, axs = plt.subplots(1, 2, figsize=(10, 0.35 * len(t) + 1.4), sharey=True)
    yy = np.arange(len(t))
    col = np.where(t.debil, "#d62728", "#4a4a4a")
    axs[0].errorbar(t.roc_auc, yy, xerr=[t.roc_auc - t.roc_ic_inf, t.roc_ic_sup - t.roc_auc], fmt="none", ecolor=col)
    axs[0].scatter(t.roc_auc, yy, c=col, s=18, zorder=3)
    axs[0].axvline(glob, color="#1f77b4", linestyle="--", linewidth=1)
    axs[0].set_xlabel("ROC-AUC de la familia frente a las negativas")
    lo = t.sensibilidad - t.sens_ic.map(lambda x: x[0])
    hi = t.sens_ic.map(lambda x: x[1]) - t.sensibilidad
    axs[1].errorbar(t.sensibilidad, yy, xerr=[lo, hi], fmt="o", color="#4a4a4a", ms=4)
    axs[1].set_xlabel("Sensibilidad con el corte de 0.5 (IC de Wilson)")
    axs[0].set_yticks(yy)
    axs[0].set_yticklabels([f"{NOMBRE_FAMILIA.get(f, f)} (n = {n:,})".replace(",", " ") for f, n in zip(t.familia, t.positivas)], fontsize=8)
    for a in axs:
        a.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- principal
def main():
    t_inicio = time.time()
    prueba = "--prueba" in sys.argv
    log = logger(ETAPA + ("_prueba" if prueba else ""))
    cfg = cargar_config()
    S, P, H = cfg["semilla"], cfg["feature_engineering"], cfg["hiperparametros"]
    D = yaml.safe_load((RAIZ / "config" / "semana12_subgrupos.yaml").read_text(encoding="utf-8"))["semana12_subgrupos"]
    EV, M, MEJ = D["evaluacion"], D["evaluacion"]["minimos"], D["mejora_condicionada"]
    REGLA, UMBRAL = MEJ["regla"], float(EV["umbral"])
    B = 20 if prueba else 200
    assert D["variante"] == H["variante"] and D["n_folds"] == H["n_folds_confirmacion"] and D["test"] is False
    assert REGLA == H["regla"], "la regla de semana12_subgrupos.yaml debe ser la de config.yaml (hiperparametros.regla)"
    HUELLA = hashlib.sha256((RAIZ / "config" / "semana12_subgrupos.yaml").read_bytes()).hexdigest()[:12]
    ACT = hp.actual(P)
    clf = hp.modelo_oficial(ACT, P, S, H["modelo"]).named_steps["clf"]
    log.info(f"referencia: D2 con A+B+C · {hp.texto_prm(ACT)} · clasificador {clf} · diseño {HUELLA}")
    log.info(f"subgrupos: {list(D['subgrupos'])} + familias de evento · mínimos {M} · umbral {UMBRAL} · {B} remuestreos · test sin medir")

    # ---------- datos: los mismos pasos de experimentos_semana11.py; las filas de test se descartan sin usarse
    df = pd.read_parquet(PROCESSED / "dataset.parquet")
    df, _ = variables_dominio.calcular(df, log)
    df = vd.marcar(df, log)
    tr = df[df.split == "train"].reset_index(drop=True)
    n_test = int((df.split == "test").sum())
    del df
    largo = tr.text.str.len().values
    tr = tr.drop(columns=["text"])
    usar = vd.filas_de_entrenamiento(tr, H["variante"]).values
    comun = ~(tr.negativa_dudosa | tr.positiva_dudosa).values
    y, grupos = tr.y.values.astype(int), tr.subject_id.values
    log.info(f"train {len(tr):,} (entrenan {usar.sum():,} filas de D2; evaluación común {comun.sum():,}) · "
             f"{n_test:,} filas de test descartadas sin usarse")
    part = {}
    for i, (a, b) in enumerate(StratifiedGroupKFold(n_splits=D["n_folds"], shuffle=True, random_state=S).split(tr, tr.y, groups=grupos), 1):
        assert not set(grupos[a]) & set(grupos[b]), f"fuga de pacientes en el fold {i}"
        part[i] = (a[usar[a]], b)

    ref_s11 = pd.read_csv(REPORTES / "semana11_folds.csv").query("experimento == 'referencia'").set_index("fold").pr_auc_comun.to_dict()
    rng = np.random.default_rng(S)
    muestra = {}
    if prueba:                                          # la misma muestra de filas para la referencia y para E3
        part = {1: part[1]}
        muestra = {1: (np.sort(rng.choice(len(part[1][0]), 4000, replace=False)),
                       np.sort(rng.choice(len(part[1][1]), 2000, replace=False)))}
    salida = INTERIM / "prueba_semana12" if prueba else REPORTES
    salida.mkdir(parents=True, exist_ok=True)

    def entrenar(nombre, pesos=None):
        """Puntaje fuera de fold de cada epicrisis de train; con pesos, la mejora E3."""
        memo_f = INTERIM / f"semana12_oof_{nombre}.npz"
        if memo_f.exists() and not prueba:
            z = np.load(memo_f, allow_pickle=False)
            if str(z["huella"]) == f"{VERSION}-{HUELLA}":
                log.info(f"{nombre}: puntajes fuera de fold tomados de {memo_f.name}")
                return z["oof"], json.loads(str(z["folds"]))
        oof, folds = np.full(len(tr), np.nan), []
        for i, (a, b) in part.items():
            d = INTERIM / "cache_hp" / f"confirmacion_k{D['n_folds']}_f{i}"
            listo = json.loads((d / "listo.json").read_text(encoding="utf-8"))
            assert listo["filas_train"] == len(a) and listo["filas_validacion"] == len(b), f"la caché del fold {i} no corresponde"
            t0 = time.time()
            Xtr, Xva, _ = hp.matrices(d, ACT)
            if prueba:
                ftr, fva = muestra[i]
                Xtr, Xva, a, b = Xtr[ftr], Xva[fva], a[ftr], b[fva]
            m = clone(clf)
            m.fit(Xtr, y[a]) if pesos is None else m.fit(Xtr, y[a], sample_weight=pesos[a])
            oof[b] = m.predict_proba(Xva)[:, 1]
            cb = comun[b]
            f = {"fold": i, "modelo": nombre, "pr_auc_comun": float(average_precision_score(y[b][cb], oof[b][cb])),
                 "roc_auc_comun": float(roc_auc_score(y[b][cb], oof[b][cb])), "segundos": round(time.time() - t0, 1)}
            if nombre == "referencia" and not prueba:
                f["control_semana11"] = float(ref_s11[i])
                f["control_dif"] = abs(f["pr_auc_comun"] - ref_s11[i])
                assert f["control_dif"] <= 1e-9, f"la referencia no reproduce la semana 11 en el fold {i}: {f['control_dif']:.2e}"
            folds.append(f)
            log.info(f"{nombre} · fold {i}: PR-AUC {f['pr_auc_comun']:.6f} · ROC-AUC {f['roc_auc_comun']:.6f} · {f['segundos']:.0f} s"
                     + (f" · control semana 11 {f['control_dif']:.1e}" if "control_dif" in f else ""))
        if not prueba:
            np.savez(memo_f, oof=oof, folds=json.dumps(folds), huella=f"{VERSION}-{HUELLA}")
        return oof, folds

    oof, folds_ref = entrenar("referencia")
    ev = comun & ~np.isnan(oof)                         # en la prueba, solo las filas de la muestra
    yv, pv, gv = y[ev], oof[ev], grupos[ev]

    # ---------- variables de los subgrupos (en las filas evaluadas)
    edad = pd.Series(pd.cut(tr.edad.values, CORTES_EDAD, labels=ETIQUETAS_EDAD)).astype(object)
    servicio = pd.Series(tr.servicio.values, dtype=object)
    sexo = pd.Series(tr.sexo.values, dtype=object)
    _, cortes_largo = pd.qcut(largo[ev], D["subgrupos"]["decil_largo"], retbins=True)
    cortes_largo[0], cortes_largo[-1] = -np.inf, np.inf
    decil_todas = pd.cut(largo, cortes_largo, labels=False) + 1
    var_todas = {
        "servicio_ingreso": servicio.where(servicio.notna(), SIN_DATO).values,
        "grupo_edad": edad.where(edad.notna(), SIN_DATO).values,
        "decil_largo": decil_todas.astype(int),
        "epoca": np.where(tr.epoca.values == 9, "CIE-9", "CIE-10"),
        "sexo": sexo.where(sexo.notna(), SIN_DATO).values,
        "paso_por_uci": np.where(tr.uci.fillna(0).values.astype(int) == 1, "Sí", "No"),
    }
    var = {k: v[ev] for k, v in var_todas.items()}
    fam_todas = [list(x) if x is not None else [] for x in tr.labels.values]
    fam = [fam_todas[i] for i in np.flatnonzero(ev)]

    # ---------- global y subgrupos de la referencia
    glob = medir(yv, pv, gv, UMBRAL, B, S)
    glob["roc_auc_media_folds"] = round(float(np.mean([f["roc_auc_comun"] for f in folds_ref])), 4)
    glob["pr_auc_media_folds"] = round(float(np.mean([f["pr_auc_comun"] for f in folds_ref])), 4)
    log.info(f"global (filas evaluadas juntas): ROC-AUC {glob['roc_auc']} [{glob['roc_ic_inf']}, {glob['roc_ic_sup']}] · "
             f"PR-AUC {glob['pr_auc']} · sensibilidad {glob['sensibilidad']} · precisión {glob['precision']}")
    tab = pd.DataFrame(por_subgrupos(var, yv, pv, gv, M, UMBRAL, B, S))
    tab["debil"] = tab.evaluable & (tab.roc_ic_sup < glob["roc_auc"])
    famt = pd.DataFrame(por_familias(fam, yv, pv, gv, D["familias_de_evento"]["minimo_positivas"], M["agrupar_si_tienen_menos_de"],
                                     UMBRAL, B, S))
    famt["debil"] = famt.evaluable & (famt.roc_ic_sup < glob["roc_auc"])
    for _, r in tab[tab.debil].iterrows():
        log.info(f"subgrupo débil: {r.variable} = {r.valor} · ROC-AUC {r.roc_auc} [{r.roc_ic_inf}, {r.roc_ic_sup}]")
    for _, r in famt[famt.debil].iterrows():
        log.info(f"familia débil: {r.familia} · ROC-AUC {r.roc_auc} [{r.roc_ic_inf}, {r.roc_ic_sup}] · sensibilidad {r.sensibilidad}")

    # ---------- E3: mejora condicionada
    debiles = [(r.variable, r.valor) for _, r in tab[tab.debil].iterrows()]
    fam_debiles = list(famt[famt.debil].familia)
    E3 = {"corrida": False, "motivo": "no hay subgrupos ni familias débiles"}
    if debiles or fam_debiles:
        en_debil = np.zeros(len(tr), bool)
        for v, val in debiles:
            en_debil |= var_todas[v].astype(str) == val
        en_debil |= np.array([bool(set(fs) & set(fam_debiles)) for fs in fam_todas]) & (y == 1)
        pesos = np.where(en_debil, float(MEJ["E3_repeso"]["peso"]), 1.0)
        log.info(f"E3: peso {MEJ['E3_repeso']['peso']} en {int(en_debil[usar].sum()):,} de {int(usar.sum()):,} filas de entrenamiento")
        oof3, folds3 = entrenar("E3_repeso", pesos)
        dif = np.array([f3["pr_auc_comun"] - fr["pr_auc_comun"] for f3, fr in zip(folds3, folds_ref)])
        regla = hp.regla_de_decision(dif, REGLA) if len(dif) > 1 else {"diferencias_por_fold": dif.round(6).tolist()}
        p3 = oof3[ev]
        en_sub = []
        for v, val in debiles:
            m = var[v].astype(str) == val
            en_sub.append({"subgrupo": f"{v} = {val}", "roc_auc_referencia": round(float(roc_auc_score(yv[m], pv[m])), 4),
                           "roc_auc_E3": round(float(roc_auc_score(yv[m], p3[m])), 4)})
        for f in fam_debiles:
            m = (np.array([f in fs for fs in fam]) & (yv == 1)) | (yv == 0)
            en_sub.append({"subgrupo": f"familia = {f}", "roc_auc_referencia": round(float(roc_auc_score(yv[m], pv[m])), 4),
                           "roc_auc_E3": round(float(roc_auc_score(yv[m], p3[m])), 4)})
        E3 = {"corrida": True, "filas_con_peso": int(en_debil[usar].sum()), "folds": folds3, "regla": regla,
              "global_E3": {"roc_auc": round(float(roc_auc_score(yv, p3)), 4), "pr_auc": round(float(average_precision_score(yv, p3)), 4)},
              "subgrupos_debiles_descriptivo": en_sub,
              "decision": ("E3 cumple la regla: candidata del curso, análisis no prerregistrado; su test no se mide en este sprint"
                           if regla.get("adopta_candidata") else "E3 no cumple la regla; se mantiene la referencia")}
        log.info(f"E3: diferencias de PR-AUC por fold {regla['diferencias_por_fold']} · {E3['decision']}")

    # ---------- salidas
    pd.DataFrame(folds_ref + (E3.get("folds") or [])).to_csv(salida / "semana12_folds.csv", index=False)
    tab.to_csv(salida / "semana12_subgrupos.csv", index=False)
    famt.to_csv(salida / "semana12_familias.csv", index=False)
    R = {"etapa": ETAPA, "generado": datetime.now().isoformat(timespec="seconds"), "prueba": prueba, "semilla": S,
         "sklearn": sklearn.__version__, "diseno": "config/semana12_subgrupos.yaml", "huella_diseno": HUELLA, "referencia": ACT,
         "protocolo": "StratifiedGroupKFold(5, shuffle=True, random_state=42) por subject_id en train; entrenan las filas de D2; "
                      "puntaje fuera de fold; se evalúan las epicrisis de validación sin etiqueta dudosa; test sin medir",
         "filas_test_descartadas": n_test, "filas_evaluadas": int(ev.sum()), "global": glob,
         "subgrupos_evaluables": int(tab.evaluable.sum()), "subgrupos_debiles": [f"{v} = {val}" for v, val in debiles],
         "familias_evaluables": int(famt.evaluable.sum()), "familias_debiles": fam_debiles, "E3": E3,
         "segundos_corrida": round(time.time() - t_inicio, 1)}
    guardar_json(R, salida / "semana12_resultados.json")
    fig_dir = salida / "figuras" if not prueba else salida
    figura_subgrupos(tab, glob["roc_auc"], fig_dir / "fig_semana12_subgrupos.png")
    figura_familias(famt, glob["roc_auc"], fig_dir / "fig_semana12_familias.png")
    log.info(f"listo en {(time.time() - t_inicio) / 60:.1f} min → {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
