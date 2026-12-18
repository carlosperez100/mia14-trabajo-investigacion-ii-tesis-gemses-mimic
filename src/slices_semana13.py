# -*- coding: utf-8 -*-
"""
SEMANA 13 · avance del sprint: slices problemáticos, causa probable con evidencia y plan de mitigación.

Enunciado (lámina “Avances siguiente semana”, clase del 04-12-2026): “Descubrir 2-5 slices problemáticos (métrica + IC + tamaño).”,
“Causa probable, con evidencia.” y “Plan de mitigación.” El diseño está en config/semana13_slices.yaml, escrito antes de calcular.

  Slices      los subgrupos y las familias evaluables de la semana 12. Cada uno se compara con los demás valores de su misma
              variable: su ROC-AUC menos el promedio ponderado de las ROC-AUC de los demás valores (la brecha), con IC de 200
              remuestreos de pacientes. Es problemático si el IC de la brecha queda bajo 0; se eligen hasta 5, los de brecha más negativa.
  Causas      C1 composición (brecha dentro de estratos de otras variables) · C2 cambio de distribución (PSI y KS) · C3 ruido de la
              etiqueta (proporción de etiquetas dudosas) · C4 señal propia (modelo del slice frente a uno de igual tamaño al azar).
  Mitigación  E4: el slice se puntúa con su modelo propio y lo demás con la referencia; se decide con la regla de las semanas 7, 8
              y 12 en la PR-AUC global. Solo para slices de variables que pueden ser predictores (no la época).

Datos y partición: los de src/analisis_subgrupos_semana12.py. La referencia no se vuelve a entrenar: se leen sus puntajes fuera de
fold (data/interim/semana12_oof_referencia.npz) y se comprueba que reproducen reportes/semana12_folds.csv. El test no se mide: sus
filas se descartan antes de cualquier cálculo. No se lee la revisión ciega.

Salidas: logs/slices_semana13_<fecha>.log · reportes/semana13_slices.csv · reportes/semana13_causas.csv ·
         reportes/semana13_folds.csv · reportes/semana13_resultados.json · reportes/figuras/fig_semana13_slices.png
Uso:  python src/slices_semana13.py            (requiere las cachés de la semana 12)
      python src/slices_semana13.py --prueba   (un fold y una muestra de filas; escribe en data/interim/prueba_semana13)
      python src/slices_semana13.py --adicional  (añadido posterior al diseño, config/semana13_adicional.yaml: causas y E4
                                                 de los slices de esa lista; escribe reportes/semana13_adicional_*)
Ningún conteo menor de 10 se publica ni se puede deducir (regla de src/eda_variables.py).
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
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import analisis_subgrupos_semana12 as s12
import experimentos_hp as hp
import variables_dominio
import variantes_datos as vd
from utils import INTERIM, PROCESSED, RAIZ, REPORTES, cargar_config, guardar_json, logger

ETAPA = "slices_semana13"
VERSION = 1
VARIABLES_C1 = ["epoca", "paso_por_uci", "grupo_edad", "sexo", "quintil_largo"]


# ---------------------------------------------------------------- slices
class Slice:
    """Un candidato: su máscara y las de los demás valores de su variable, en las filas evaluadas."""

    def __init__(self, tipo, variable, valor, m, otros, y):
        self.tipo, self.variable, self.valor, self.m, self.otros = tipo, variable, valor, m, otros
        self.nombre = f"familia = {valor}" if tipo == "familia" else f"{variable} = {valor}"
        self.y = y

    def tam(self, mask, w=None):
        """Tamaño para ponderar: epicrisis en subgrupos; positivas en familias."""
        sel = mask & (self.y == 1) if self.tipo == "familia" else mask
        return float(sel.sum() if w is None else w[sel].sum())


def cumple(y, mask, tipo, M, min_fam):
    n, npos = int(mask.sum()), int(y[mask].sum())
    if tipo == "familia":
        return npos >= min_fam and n - npos >= M["por_clase"]
    return n >= M["epicrisis"] and min(npos, n - npos) >= M["por_clase"]


def auc(y, p, mask, w=None):
    return float(roc_auc_score(y[mask], p[mask], sample_weight=None if w is None else w[mask]))


def brecha(s, y, p, base, M, min_fam, w=None, revisar=True):
    """ROC-AUC del slice menos el promedio ponderado de las ROC-AUC de los demás valores, dentro de base.
    Devuelve (brecha, auc_slice, auc_demas) o None si el slice o todos los demás quedan bajo los mínimos."""
    ms = s.m & base
    if revisar and not cumple(y, ms, s.tipo, M, min_fam):
        return None
    if w is not None and (w[ms & (y == 1)].sum() == 0 or w[ms & (y == 0)].sum() == 0):
        return None
    a_s = auc(y, p, ms, w)
    vals, pesos = [], []
    for mo in s.otros:
        o = mo & base
        if revisar and not cumple(y, o, s.tipo, M, min_fam):
            continue
        if w is not None and (w[o & (y == 1)].sum() == 0 or w[o & (y == 0)].sum() == 0):
            continue
        vals.append(auc(y, p, o, w))
        pesos.append(s.tam(o, w))
    if not vals:
        return None
    demas = float(np.average(vals, weights=pesos))
    return a_s - demas, a_s, demas


def ic_brechas(slices, y, p, g, M, min_fam, B, semilla):
    """IC 95 % de percentiles de la brecha de cada slice, con B remuestreos de pacientes (los mismos para todos los slices)."""
    rng = np.random.default_rng(semilla)
    uniq, inv = np.unique(g, return_inverse=True)
    base = np.ones(len(y), bool)
    vals = {s.nombre: [] for s in slices}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        for s in slices:
            r = brecha(s, y, p, base, M, min_fam, w=w, revisar=False)
            if r is not None:
                vals[s.nombre].append(r[0])
    return {k: (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4), len(v)) for k, v in vals.items()}


def ic_diferencia(y, pa, pb, g, B, semilla):
    """IC 95 % de ROC-AUC(pa) − ROC-AUC(pb) en las mismas filas, con remuestreo de pacientes."""
    rng = np.random.default_rng(semilla)
    uniq, inv = np.unique(g, return_inverse=True)
    vals = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
            continue
        vals.append(roc_auc_score(y, pa, sample_weight=w) - roc_auc_score(y, pb, sample_weight=w))
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


# ---------------------------------------------------------------- causas
def psi(a, b, n_bins=10):
    """PSI de a (slice) frente a b (demás valores), con los deciles de b; las proporciones vacías se llevan a 1e-4."""
    cortes = np.unique(np.quantile(b, np.linspace(0, 1, n_bins + 1)[1:-1]))
    pa = np.bincount(np.searchsorted(cortes, a, side="right"), minlength=len(cortes) + 1) / len(a)
    pb = np.bincount(np.searchsorted(cortes, b, side="right"), minlength=len(cortes) + 1) / len(b)
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
    return round(float(np.sum((pa - pb) * np.log(pa / pb))), 4)


def ks(a, b):
    return round(float(ks_2samp(a, b).statistic), 4)


def proporcion(k, n):
    """Proporción con IC de Wilson; no se publica si deja deducir un conteo menor de 10."""
    if n == 0 or min(k, n - k) < s12.MIN_CONTEO:
        return None, None, "no se publica: dejaría deducir un conteo menor de 10"
    return round(k / n, 4), s12.wilson(k, n), None


# ---------------------------------------------------------------- figura
def figura(tab, ruta):
    t = tab.dropna(subset=["brecha"]).copy()
    t["etiqueta"] = np.where(t.tipo == "familia", "Familia: " + t.valor.map(lambda v: s12.NOMBRE_FAMILIA.get(v, v)),
                             t.variable.map(s12.NOMBRES) + ": " + t.valor)
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.27 * len(t) + 1.3))
    col = np.where(t.seleccionado, "#d62728", np.where(t.problematico, "#ff7f0e", "#4a4a4a"))
    yy = np.arange(len(t))
    ax.errorbar(t.brecha, yy, xerr=[t.brecha - t.brecha_ic_inf, t.brecha_ic_sup - t.brecha], fmt="none", ecolor=col, elinewidth=1.2)
    ax.scatter(t.brecha, yy, c=col, s=18, zorder=3)
    ax.axvline(0, color="#1f77b4", linestyle="--", linewidth=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(t.etiqueta, fontsize=7)
    ax.set_xlabel("Brecha de ROC-AUC frente a los demás valores de su variable, con IC 95 %\n"
                  "(rojo: seleccionado; naranja: problemático no seleccionado)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- principal
def main():
    t_inicio = time.time()
    prueba = "--prueba" in sys.argv
    adicional = "--adicional" in sys.argv
    assert not (prueba and adicional), "--prueba y --adicional no se combinan"
    log = logger(ETAPA + ("_prueba" if prueba else "") + ("_adicional" if adicional else ""))
    cfg = cargar_config()
    S, P, H = cfg["semilla"], cfg["feature_engineering"], cfg["hiperparametros"]
    D = yaml.safe_load((RAIZ / "config" / "semana13_slices.yaml").read_text(encoding="utf-8"))["semana13_slices"]
    D12 = yaml.safe_load((RAIZ / "config" / "semana12_subgrupos.yaml").read_text(encoding="utf-8"))["semana12_subgrupos"]
    M, MIN_FAM = D12["evaluacion"]["minimos"], D12["familias_de_evento"]["minimo_positivas"]
    REGLA, UMBRAL = D["mitigacion"]["E4_modelo_propio"]["regla"], float(D12["evaluacion"]["umbral"])
    assert REGLA == H["regla"], "la regla de semana13_slices.yaml debe ser la de config.yaml (hiperparametros.regla)"
    assert D["test"] is False and D12["test"] is False
    B = 20 if prueba else 200
    HUELLA = hashlib.sha256((RAIZ / "config" / "semana13_slices.yaml").read_bytes()).hexdigest()[:12]
    ACT = hp.actual(P)
    clf = hp.modelo_oficial(ACT, P, S, H["modelo"]).named_steps["clf"]
    log.info(f"referencia de la semana 12 · {hp.texto_prm(ACT)} · clasificador {clf} · diseño {HUELLA} · {B} remuestreos · test sin medir")
    if adicional:
        ruta_ad = RAIZ / "config" / "semana13_adicional.yaml"
        AD = yaml.safe_load(ruta_ad.read_text(encoding="utf-8"))["semana13_adicional"]
        HUELLA_AD = hashlib.sha256(ruta_ad.read_bytes()).hexdigest()[:12]
        previo = pd.read_csv(REPORTES / "semana13_slices.csv")
        previo["nombre"] = np.where(previo.tipo == "familia", "familia = " + previo.valor.astype(str),
                                    previo.variable + " = " + previo.valor.astype(str))
        log.info(f"AÑADIDO posterior al diseño registrado · {ruta_ad.relative_to(RAIZ)} ({HUELLA_AD}) · slices {AD['slices']}")

    # ---------- datos: los mismos pasos de la semana 12; las filas de test se descartan sin usarse
    df = pd.read_parquet(PROCESSED / "dataset.parquet")
    df, _ = variables_dominio.calcular(df, log)
    df = vd.marcar(df, log)
    tr = df[df.split == "train"].reset_index(drop=True)
    n_test = int((df.split == "test").sum())
    del df
    largo = tr.text.str.len().values
    tr = tr.drop(columns=["text"])
    usar = vd.filas_de_entrenamiento(tr, D12["variante"]).values
    comun = ~(tr.negativa_dudosa | tr.positiva_dudosa).values
    dudosa = (tr.negativa_dudosa | tr.positiva_dudosa).values
    y, grupos = tr.y.values.astype(int), tr.subject_id.values
    part = {}
    for i, (a, b) in enumerate(StratifiedGroupKFold(n_splits=D12["n_folds"], shuffle=True, random_state=S).split(tr, tr.y, groups=grupos), 1):
        assert not set(grupos[a]) & set(grupos[b]), f"fuga de pacientes en el fold {i}"
        part[i] = (a[usar[a]], b)

    # ---------- puntajes de la referencia (semana 12) y control
    z = np.load(INTERIM / D["puntajes"].split("/")[-1], allow_pickle=False)
    oof = z["oof"]
    f12 = pd.read_csv(REPORTES / "semana12_folds.csv").query("modelo == 'referencia'").set_index("fold")
    folds_ref = []
    for i, (a, b) in part.items():
        cb = b[comun[b]]
        pr, ro = float(average_precision_score(y[cb], oof[cb])), float(roc_auc_score(y[cb], oof[cb]))
        dif = max(abs(pr - f12.loc[i, "pr_auc_comun"]), abs(ro - f12.loc[i, "roc_auc_comun"]))
        assert dif <= 1e-9, f"los puntajes no reproducen la semana 12 en el fold {i}: {dif:.2e}"
        folds_ref.append({"fold": i, "modelo": "referencia", "pr_auc_comun": pr, "roc_auc_comun": ro, "control_dif": dif})
    log.info(f"control: los puntajes reproducen la semana 12 en los {len(part)} folds (diferencia máxima "
             f"{max(f['control_dif'] for f in folds_ref):.1e})")

    rng = np.random.default_rng(S)
    if prueba:                                         # un fold y una muestra de filas evaluadas
        part = {1: part[1]}
        b1 = part[1][1]
        ev = np.zeros(len(tr), bool)
        ev[np.sort(rng.choice(b1[comun[b1]], 6000, replace=False))] = True
    else:
        ev = comun & ~np.isnan(oof)
    salida = INTERIM / "prueba_semana13" if prueba else REPORTES
    salida.mkdir(parents=True, exist_ok=True)
    yv, pv, gv = y[ev], oof[ev], grupos[ev]
    log.info(f"train {len(tr):,} · filas evaluadas {ev.sum():,} · {n_test:,} filas de test descartadas sin usarse")

    # ---------- variables (las de la semana 12) y candidatos
    edad = pd.Series(pd.cut(tr.edad.values, s12.CORTES_EDAD, labels=s12.ETIQUETAS_EDAD)).astype(object)
    servicio = pd.Series(tr.servicio.values, dtype=object)
    sexo = pd.Series(tr.sexo.values, dtype=object)
    _, cortes_largo = pd.qcut(largo[comun & ~np.isnan(oof)], D12["subgrupos"]["decil_largo"], retbins=True)
    cortes_largo[0], cortes_largo[-1] = -np.inf, np.inf
    decil = (pd.cut(largo, cortes_largo, labels=False) + 1).astype(int)
    var_todas = {
        "servicio_ingreso": servicio.where(servicio.notna(), s12.SIN_DATO).values.astype(str),
        "grupo_edad": edad.where(edad.notna(), s12.SIN_DATO).values.astype(str),
        "decil_largo": decil.astype(str),
        "epoca": np.where(tr.epoca.values == 9, "CIE-9", "CIE-10"),
        "sexo": sexo.where(sexo.notna(), s12.SIN_DATO).values.astype(str),
        "paso_por_uci": np.where(tr.uci.fillna(0).values.astype(int) == 1, "Sí", "No"),
        "quintil_largo": ((decil + 1) // 2).astype(str),
    }
    var = {k: v[ev] for k, v in var_todas.items()}
    fam_todas = [list(x) if x is not None else [] for x in tr.labels.values]
    tiene = {}
    t12 = pd.read_csv(REPORTES / "semana12_subgrupos.csv").query("evaluable")
    f12f = pd.read_csv(REPORTES / "semana12_familias.csv").query("evaluable")
    for f in f12f.familia:
        tiene[f] = np.array([f in fs for fs in fam_todas]) & (y == 1)
    neg = yv == 0
    slices = []
    for v, grupo_v in t12.groupby("variable", sort=False):
        valores = list(grupo_v.valor.astype(str))
        mascaras = {val: var[v] == val for val in valores}
        for val in valores:
            slices.append(Slice("subgrupo", v, val, mascaras[val], [mascaras[o] for o in valores if o != val], yv))
    fam_m = {f: tiene[f][ev] | neg for f in f12f.familia}
    for f in f12f.familia:
        slices.append(Slice("familia", "familia", f, fam_m[f], [fam_m[o] for o in f12f.familia if o != f], yv))
    log.info(f"candidatos: {sum(s.tipo == 'subgrupo' for s in slices)} subgrupos y {sum(s.tipo == 'familia' for s in slices)} familias")

    # ---------- brecha de cada candidato, IC y selección
    todo = np.ones(len(yv), bool)
    if adicional:   # la brecha y su IC ya están publicados en reportes/semana13_slices.csv; no se vuelven a remuestrear
        assert [s.nombre for s in slices] == list(previo.nombre), "los candidatos no coinciden con los publicados"
        ics = {r.nombre: (r.brecha_ic_inf, r.brecha_ic_sup, int(r.remuestreos)) if r.remuestreos else (None, None, 0)
               for r in previo.itertuples()}
    else:
        ics = ic_brechas(slices, yv, pv, gv, M, MIN_FAM, B, S)
    filas = []
    for s in slices:
        r = brecha(s, yv, pv, todo, M, MIN_FAM)
        lo, hi, nb = ics[s.nombre] if ics[s.nombre][2] else (None, None, 0)
        fila = {"tipo": s.tipo, "variable": s.variable, "valor": s.valor, "tamano": int(s.tam(s.m)),
                "unidad_tamano": "positivas" if s.tipo == "familia" else "epicrisis",
                "roc_auc": None if r is None else round(r[1], 4), "roc_auc_demas": None if r is None else round(r[2], 4),
                "brecha": None if r is None else round(r[0], 4), "brecha_ic_inf": lo, "brecha_ic_sup": hi, "remuestreos": nb}
        ref12 = (f12f[f12f.familia == s.valor] if s.tipo == "familia"
                 else t12[(t12.variable == s.variable) & (t12.valor.astype(str) == s.valor)]).iloc[0]
        fila.update({"roc_ic_inf_semana12": ref12.roc_ic_inf, "roc_ic_sup_semana12": ref12.roc_ic_sup})
        if not prueba and r is not None:
            assert abs(r[1] - ref12.roc_auc) < 5e-5, f"{s.nombre}: la ROC-AUC no coincide con la semana 12"
        if s.tipo == "subgrupo":
            m = s.m
            det = pv[m] >= UMBRAL
            tp, pos = int((det & (yv[m] == 1)).sum()), int((yv[m] == 1).sum())
            fila.update({"prevalencia": round(float(yv[m].mean()), 4),
                         "sensibilidad": round(tp / pos, 4) if min(tp, pos - tp) >= s12.MIN_CONTEO else None})
        filas.append(fila)
    tab = pd.DataFrame(filas)
    tab["problematico"] = tab.brecha.notna() & tab.brecha_ic_sup.notna() & (tab.brecha_ic_sup < 0)   # con brecha puntual (mínimos cumplidos)
    if adicional:   # los slices de la lista del añadido, que deben ser problemáticos en lo publicado
        dif_b = float((tab.brecha.fillna(9.0) - previo.brecha.fillna(9.0)).abs().max())
        assert dif_b < 5e-5, f"las brechas no reproducen las publicadas ({dif_b:.1e})"
        elegidos = [k for k, s in enumerate(slices) if s.nombre in AD["slices"]]
        assert len(elegidos) == len(AD["slices"]) and bool(tab.loc[elegidos, "problematico"].all()), \
            "cada slice del añadido debe existir y ser problemático en lo publicado"
        assert not previo.loc[elegidos, "seleccionado"].any(), "el añadido no repite slices ya elegidos"
        log.info(f"control: las brechas reproducen las publicadas (diferencia máxima {dif_b:.1e})")
    else:
        orden = tab[tab.problematico].sort_values("brecha")
        elegidos = list(orden.index[:5])
    tab["seleccionado"] = tab.index.isin(elegidos)
    log.info(f"problemáticos: {int(tab.problematico.sum())} de {len(tab)} · seleccionados: {len(elegidos)}")
    for _, r in tab.loc[elegidos].iterrows():
        log.info(f"  {r.variable} = {r.valor} · tamaño {r.tamano} {r.unidad_tamano} · ROC-AUC {r.roc_auc} frente a {r.roc_auc_demas} · "
                 f"brecha {r.brecha} [{r.brecha_ic_inf}, {r.brecha_ic_sup}]")
    sel = [slices[i] for i in elegidos]

    # ---------- causas C1 a C3
    causas = []
    for s in sel:
        r0 = brecha(s, yv, pv, todo, M, MIN_FAM)
        c = {"slice": s.nombre, "brecha": round(r0[0], 4)}
        # C1: composición
        for V in VARIABLES_C1:
            if V == s.variable or (s.variable == "decil_largo" and V == "quintil_largo"):
                continue
            num, den = 0.0, 0.0
            for val in np.unique(var[V]):
                if val == s12.SIN_DATO:
                    continue
                rb = brecha(s, yv, pv, var[V] == val, M, MIN_FAM)
                if rb is not None:
                    peso = s.tam(s.m & (var[V] == val))
                    num, den = num + rb[0] * peso, den + peso
            c[f"C1_{V}_brecha_dentro"] = round(num / den, 4) if den else None
            c[f"C1_{V}_cobertura"] = round(den / s.tam(s.m), 4) if den else 0.0
        # C2: cambio de distribución
        demas = np.zeros(len(yv), bool)
        for mo in s.otros:
            demas |= mo
        if s.tipo == "familia":
            a_pos, b_pos = s.m & (yv == 1), demas & (yv == 1) & ~s.m
            largo_ev = largo[ev]
            c.update({"C2_psi_largo": psi(largo_ev[a_pos], largo_ev[b_pos]), "C2_ks_largo": ks(largo_ev[a_pos], largo_ev[b_pos]),
                      "C2_psi_puntaje_pos": psi(pv[a_pos], pv[b_pos]), "C2_ks_puntaje_pos": ks(pv[a_pos], pv[b_pos]),
                      "C2_mediana_puntaje_pos": round(float(np.median(pv[a_pos])), 4),
                      "C2_mediana_puntaje_pos_demas": round(float(np.median(pv[b_pos])), 4)})
        else:
            largo_ev = largo[ev]
            c.update({"C2_psi_largo": psi(largo_ev[s.m], largo_ev[demas]), "C2_ks_largo": ks(largo_ev[s.m], largo_ev[demas])})
            for nom, k in (("pos", 1), ("neg", 0)):
                a_, b_ = s.m & (yv == k), demas & (yv == k)
                c.update({f"C2_psi_puntaje_{nom}": psi(pv[a_], pv[b_]), f"C2_ks_puntaje_{nom}": ks(pv[a_], pv[b_]),
                          f"C2_mediana_puntaje_{nom}": round(float(np.median(pv[a_])), 4),
                          f"C2_mediana_puntaje_{nom}_demas": round(float(np.median(pv[b_])), 4)})
            c["C2_prevalencia"], c["C2_prevalencia_demas"] = round(float(yv[s.m].mean()), 4), round(float(yv[demas].mean()), 4)
        # C3: ruido de la etiqueta, en todo train
        if s.tipo == "familia":
            ms_all = tiene[s.valor]
            otras = np.zeros(len(tr), bool)
            for f in f12f.familia:
                if f != s.valor:
                    otras |= tiene[f]
            otras &= ~ms_all
            k1, n1 = int(tr.positiva_dudosa.values[ms_all].sum()), int(ms_all.sum())
            k0, n0 = int(tr.positiva_dudosa.values[otras].sum()), int(otras.sum())
        else:
            ms_all = var_todas[s.variable] == s.valor
            otras = np.isin(var_todas[s.variable], [o for o in t12[t12.variable == s.variable].valor.astype(str) if o != s.valor])
            k1, n1 = int(dudosa[ms_all].sum()), int(ms_all.sum())
            k0, n0 = int(dudosa[otras].sum()), int(otras.sum())
        p1, ic1, nota1 = proporcion(k1, n1)
        p0, ic0, nota0 = proporcion(k0, n0)
        c.update({"C3_dudosas": p1, "C3_dudosas_ic": ic1, "C3_dudosas_demas": p0, "C3_dudosas_demas_ic": ic0,
                  "C3_nota": nota1 or nota0})
        causas.append(c)

    # ---------- C4: señal propia y E4 (solo subgrupos)
    sub_sel = [s for s in sel if s.tipo == "subgrupo"]
    propio = {s.nombre: np.full(len(tr), np.nan) for s in sub_sel}
    igual = {s.nombre: np.full(len(tr), np.nan) for s in sub_sel}
    folds = list(folds_ref) if not prueba else []
    for i, (a, b) in part.items():
        if not sub_sel:
            break
        d = INTERIM / "cache_hp" / f"confirmacion_k{D12['n_folds']}_f{i}"
        Xtr, Xva, _ = hp.matrices(d, ACT)
        assert Xtr.shape[0] == len(a) and Xva.shape[0] == len(b), f"la caché del fold {i} no corresponde"   # control añadido tras la auditoría
        for j, s in enumerate(sub_sel):
            en_s = var_todas[s.variable] == s.valor
            r = np.random.default_rng([S, i, j])
            fila_s = np.flatnonzero(en_s[a])          # posiciones dentro de las filas de entrenamiento del fold
            if prueba and len(fila_s) > 3000:
                fila_s = np.sort(r.choice(fila_s, 3000, replace=False))
            fila_igual = np.sort(r.choice(len(a), len(fila_s), replace=False))
            vb = np.flatnonzero(en_s[b])
            t0 = time.time()
            m1, m2 = clone(clf), clone(clf)
            m1.fit(Xtr[fila_s], y[a][fila_s])
            m2.fit(Xtr[fila_igual], y[a][fila_igual])
            propio[s.nombre][b[vb]] = m1.predict_proba(Xva[vb])[:, 1]
            igual[s.nombre][b[vb]] = m2.predict_proba(Xva[vb])[:, 1]
            log.info(f"C4 · fold {i} · {s.nombre}: {len(fila_s):,} filas de entrenamiento · {time.time() - t0:.0f} s")
        del Xtr, Xva

    filas_c4 = []
    for s in sub_sel:
        en_s = (var_todas[s.variable] == s.valor) & ev & ~np.isnan(propio[s.nombre])
        ys, gs = y[en_s], grupos[en_s]
        pr_, pi_, pf_ = propio[s.nombre][en_s], igual[s.nombre][en_s], oof[en_s]
        c4 = {"slice": s.nombre, "C4_roc_auc_propio": round(float(roc_auc_score(ys, pr_)), 4),
              "C4_roc_auc_igual_tamano": round(float(roc_auc_score(ys, pi_)), 4),
              "C4_roc_auc_referencia": round(float(roc_auc_score(ys, pf_)), 4)}
        c4["C4_propio_menos_igual"] = round(c4["C4_roc_auc_propio"] - c4["C4_roc_auc_igual_tamano"], 4)
        c4["C4_propio_menos_igual_ic"] = ic_diferencia(ys, pr_, pi_, gs, B, S)
        c4["C4_propio_menos_referencia"] = round(c4["C4_roc_auc_propio"] - c4["C4_roc_auc_referencia"], 4)
        c4["C4_propio_menos_referencia_ic"] = ic_diferencia(ys, pr_, pf_, gs, B, S)
        filas_c4.append(c4)
    for c in causas:
        c.update(next((x for x in filas_c4 if x["slice"] == c["slice"]), {}))

    E4 = []
    for s in sub_sel:
        if s.variable not in D["predictores_admisibles"]:
            E4.append({"slice": s.nombre, "corrido": False, "motivo": D["no_admisibles"].get(s.variable, "variable no admisible")})
            continue
        o4 = oof.copy()
        en_s = var_todas[s.variable] == s.valor
        hay = en_s & ~np.isnan(propio[s.nombre])
        o4[hay] = propio[s.nombre][hay]
        f4 = []
        for i, (a, b) in part.items():
            cb = b[comun[b]]
            if prueba:
                cb = cb[ev[cb]]
            f4.append({"fold": i, "modelo": f"E4 · {s.nombre}", "pr_auc_comun": float(average_precision_score(y[cb], o4[cb])),
                       "roc_auc_comun": float(roc_auc_score(y[cb], o4[cb])),
                       "pr_auc_referencia_mismas_filas": float(average_precision_score(y[cb], oof[cb]))})   # en la prueba, las de la muestra
        dif = np.array([x["pr_auc_comun"] - x["pr_auc_referencia_mismas_filas"] for x in f4])
        regla = hp.regla_de_decision(dif, REGLA) if len(dif) > 1 else {"diferencias_por_fold": dif.round(6).tolist()}
        m = en_s[ev]
        E4.append({"slice": s.nombre, "corrido": True, "folds": f4, "regla": regla,
                   "global_E4": {"roc_auc": round(float(roc_auc_score(yv, o4[ev])), 4),
                                 "pr_auc": round(float(average_precision_score(yv, o4[ev])), 4)},
                   "roc_auc_slice_referencia": round(float(roc_auc_score(yv[m], pv[m])), 4),
                   "roc_auc_slice_E4": round(float(roc_auc_score(yv[m], o4[ev][m])), 4),
                   "decision": ("cumple la regla: candidata del curso, análisis no prerregistrado; su test no se mide en este avance"
                                if regla.get("adopta_candidata") else "no cumple la regla; se mantiene la referencia")})
        folds += f4
        log.info(f"E4 · {s.nombre}: diferencias de PR-AUC por fold {regla['diferencias_por_fold']} · {E4[-1]['decision']}")

    # ---------- salidas
    if adicional:   # archivos aparte; las salidas registradas no se tocan
        pd.DataFrame(causas).to_csv(salida / "semana13_adicional_causas.csv", index=False)
        pd.DataFrame(folds).to_csv(salida / "semana13_adicional_folds.csv", index=False)
        R = {"etapa": ETAPA + "_adicional", "version": VERSION, "generado": datetime.now().isoformat(timespec="seconds"),
             "rotulo": AD["rotulo"], "diseno_adicional": "config/semana13_adicional.yaml", "huella_adicional": HUELLA_AD,
             "diseno_registrado": "config/semana13_slices.yaml", "huella_diseno": HUELLA, "semilla": S,
             "sklearn": sklearn.__version__, "filas_test_descartadas": n_test, "filas_evaluadas": int(ev.sum()),
             "remuestreos_ic_diferencias": B, "slices": [s.nombre for s in sel], "causas": causas, "E4": E4,
             "E4_corridos": sum(e["corrido"] for e in E4), "segundos_corrida": round(time.time() - t_inicio, 1)}
        guardar_json(R, salida / "semana13_adicional_resultados.json")
        log.info(f"listo en {(time.time() - t_inicio) / 60:.1f} min → semana13_adicional_*")
        return
    tab.to_csv(salida / "semana13_slices.csv", index=False)
    pd.DataFrame(causas).to_csv(salida / "semana13_causas.csv", index=False)
    pd.DataFrame(folds).to_csv(salida / "semana13_folds.csv", index=False)
    R = {"etapa": ETAPA, "version": VERSION, "generado": datetime.now().isoformat(timespec="seconds"), "prueba": prueba, "semilla": S,
         "sklearn": sklearn.__version__, "diseno": "config/semana13_slices.yaml", "huella_diseno": HUELLA,
         "protocolo": "puntajes fuera de fold de la semana 12 (StratifiedGroupKFold(5, shuffle=True, random_state=42) por subject_id en "
                      "train; entrenan las filas de D2); se evalúan las epicrisis de validación sin etiqueta dudosa; test sin medir",
         "filas_test_descartadas": n_test, "filas_evaluadas": int(ev.sum()), "remuestreos": B,
         "candidatos": len(tab), "problematicos": int(tab.problematico.sum()), "seleccionados": [s.nombre for s in sel],
         "causas": causas, "E4": E4, "E4_corridos": sum(e["corrido"] for e in E4),
         "segundos_corrida": round(time.time() - t_inicio, 1)}
    guardar_json(R, salida / "semana13_resultados.json")
    figura(tab, (salida / "figuras" if not prueba else salida) / "fig_semana13_slices.png")
    log.info(f"listo en {(time.time() - t_inicio) / 60:.1f} min → {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
