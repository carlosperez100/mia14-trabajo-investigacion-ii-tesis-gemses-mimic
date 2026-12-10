# -*- coding: utf-8 -*-
"""
SEMANA 13 · experimento obligatorio del catálogo del último sprint: ablación por grupos de atributos.

Se parte de la configuración vigente (la referencia de la semana 12: D2 con A+B+C) y en cada variante se retira un solo componente:
un bloque (A palabras, B bigramas, C dominio), todo el texto (A y B) o un grupo del bloque C. Cada variante se reentrena en los mismos
5 folds y se evalúa en las mismas filas que la referencia. El diseño está en config/semana13_ablacion.yaml, escrito antes de calcular.

Cálculo: A y B salen de la caché de conteos de la semana 7 (data/interim/cache_hp/confirmacion_k5_f<i>), con el mismo TF-IDF que
experimentos_hp.matrices. El bloque C sin un grupo se arma de nuevo con src/features.py, ajustado en las filas de entrenamiento del fold.
Controles: la variante A+B+C reproduce los puntajes de la semana 12, y el bloque C completo armado de nuevo coincide con el de la caché.
El test no se mide: sus filas se descartan antes de cualquier cálculo. No se lee la revisión ciega.

Salidas: logs/ablacion_semana13_<fecha>.log · reportes/semana13_ablacion.csv · reportes/semana13_ablacion_folds.csv ·
         reportes/semana13_ablacion_resultados.json · reportes/figuras/fig_semana13_ablacion.png
Uso:  python src/ablacion_semana13.py            (requiere las cachés de las semanas 7 y 12)
      python src/ablacion_semana13.py --prueba   (un fold, dos variantes y una muestra de filas; escribe en data/interim/prueba_ablacion13)
"""
import hashlib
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
from scipy import sparse
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import experimentos_hp as hp
import features
import variables_dominio
import variantes_datos as vd
from utils import INTERIM, PROCESSED, RAIZ, REPORTES, cargar_config, guardar_json, logger

ETAPA = "ablacion_semana13"
VERSION = 1


def bloques_texto(d, prm):
    """A y B de una partición por separado, con el mismo cálculo que experimentos_hp.matrices."""
    out = {}
    for b in hp.BLOQUES_TEXTO:
        cols = hp.seleccion(hp.cargar_meta(d / f"{b}_meta.npz"), prm[f"{b}_min_df"], prm[f"{b}_max_features"])
        Xtr = hp.a_float(sparse.load_npz(d / f"{b}_tr.npz")[:, cols])
        Xva = hp.a_float(sparse.load_npz(d / f"{b}_va.npz")[:, cols])
        t = TfidfTransformer(sublinear_tf=prm["sublinear_tf"]).fit(Xtr)
        out[b] = (t.transform(Xtr, copy=False), t.transform(Xva, copy=False))
    return out


def bloque_c(dom, a, b, PC, grupos):
    """Bloque C con los grupos pedidos, ajustado en las filas a y aplicado a las filas b (como features.bloque)."""
    cols = features.columnas_dominio(grupos)
    tf = features.dominio(PC, grupos)
    return sparse.csr_matrix(tf.fit_transform(dom.iloc[a][cols])), sparse.csr_matrix(tf.transform(dom.iloc[b][cols]))


def ic_dif(y, pa, pb, g, B, semilla):
    """IC 95 % de percentiles de la diferencia de PR-AUC y de ROC-AUC (pa − pb), con B remuestreos de pacientes.
    La secuencia de remuestreos depende solo de la semilla, de modo que es la misma para todas las variantes."""
    rng = np.random.default_rng(semilla)
    uniq, inv = np.unique(g, return_inverse=True)
    dpr, dro = [], []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
            continue
        dpr.append(average_precision_score(y, pa, sample_weight=w) - average_precision_score(y, pb, sample_weight=w))
        dro.append(roc_auc_score(y, pa, sample_weight=w) - roc_auc_score(y, pb, sample_weight=w))
    q = lambda v: (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4))
    return q(dpr), q(dro), len(dpr)


def lectura(dif, R):
    """Aplica la regla en las dos direcciones a las diferencias por fold (variante − referencia)."""
    aporta = hp.regla_de_decision(-dif, R)
    mejora = hp.regla_de_decision(dif, R)
    texto = ("aporta" if aporta["adopta_candidata"] else "retirarlo mejora" if mejora["adopta_candidata"] else "sin diferencia según la regla")
    return texto, aporta, mejora


def figura(tab, folds, ruta):
    t = tab.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.4))
    for k, r in t.iterrows():
        d = folds[folds.variante == r.variante].dif_pr_auc.values
        ax.scatter(d, np.full(len(d), k), s=14, color="#7f7f7f", zorder=2)
        col = "#d62728" if r.lectura == "aporta" else "#2ca02c" if r.lectura == "retirarlo mejora" else "#4a4a4a"
        ax.errorbar(r.dif_pr_auc_global, k, xerr=[[r.dif_pr_auc_global - r.dif_pr_auc_ic_inf], [r.dif_pr_auc_ic_sup - r.dif_pr_auc_global]],
                    fmt="o", color=col, ms=6, elinewidth=1.4, zorder=3)
    ax.axvline(0, color="#1f77b4", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.etiqueta, fontsize=8)
    ax.set_xlabel("PR-AUC de la variante menos PR-AUC de la referencia (A+B+C)\n"
                  "círculo: todas las filas evaluadas, con IC 95 %; puntos grises: cada fold\n"
                  "rojo: el componente aporta según la regla; gris oscuro: sin diferencia según la regla")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    t_inicio = time.time()
    prueba = "--prueba" in sys.argv
    log = logger(ETAPA + ("_prueba" if prueba else ""))
    cfg = cargar_config()
    S, P, H = cfg["semilla"], cfg["feature_engineering"], cfg["hiperparametros"]
    ruta_d = RAIZ / "config" / "semana13_ablacion.yaml"
    D = yaml.safe_load(ruta_d.read_text(encoding="utf-8"))["semana13_ablacion"]
    D12 = yaml.safe_load((RAIZ / "config" / "semana12_subgrupos.yaml").read_text(encoding="utf-8"))["semana12_subgrupos"]
    HUELLA = hashlib.sha256(ruta_d.read_bytes()).hexdigest()[:12]
    assert D["test"] is False and D12["test"] is False and D12["variante"] == "D2" and D12["n_folds"] == 5
    GRUPOS = list(P["C"]["grupos"])
    VARS = D["variantes"]
    assert all(v.get("sin_grupo") in (None, *GRUPOS) for v in VARS.values())
    assert {v["sin_grupo"] for v in VARS.values() if "sin_grupo" in v} == set(GRUPOS), "debe haber una variante por grupo de C"
    if prueba:
        VARS = {k: VARS[k] for k in ("sin_A", "sin_C_nota")}
    B = 20 if prueba else 200
    ACT = hp.actual(P)
    clf = hp.modelo_oficial(ACT, P, S, H["modelo"]).named_steps["clf"]
    log.info(f"referencia de la semana 12 · {hp.texto_prm(ACT)} · clasificador {clf} · diseño {HUELLA} · {len(VARS)} variantes · "
             f"{B} remuestreos · test sin medir")

    # ---------- datos: los pasos de la semana 12; las filas de test se descartan sin usarse
    df = pd.read_parquet(PROCESSED / "dataset.parquet")
    df, _ = variables_dominio.calcular(df, log)
    df = vd.marcar(df, log)
    tr = df[df.split == "train"].reset_index(drop=True)
    n_test = int((df.split == "test").sum())
    del df
    dom = tr[features.columnas_dominio(GRUPOS)]
    usar = vd.filas_de_entrenamiento(tr, D12["variante"]).values
    comun = ~(tr.negativa_dudosa | tr.positiva_dudosa).values
    y, grupos = tr.y.values.astype(int), tr.subject_id.values
    part = {}
    for i, (a, b) in enumerate(StratifiedGroupKFold(n_splits=D12["n_folds"], shuffle=True, random_state=S).split(tr, tr.y, groups=grupos), 1):
        assert not set(grupos[a]) & set(grupos[b]), f"fuga de pacientes en el fold {i}"
        part[i] = (a[usar[a]], b)
    oof = np.load(INTERIM / D["puntajes_referencia"].split("/")[-1], allow_pickle=False)["oof"]
    f12 = pd.read_csv(REPORTES / "semana12_folds.csv").query("modelo == 'referencia'").set_index("fold")
    log.info(f"train {len(tr):,} · {n_test:,} filas de test descartadas sin usarse")

    rng = np.random.default_rng(S)
    if prueba:
        part = {1: part[1]}
    salida = INTERIM / "prueba_ablacion13" if prueba else REPORTES
    salida.mkdir(parents=True, exist_ok=True)

    pred = {k: np.full(len(tr), np.nan) for k in VARS}
    filas, controles = [], []
    for i, (a, b) in part.items():
        d = INTERIM / "cache_hp" / f"confirmacion_k{D12['n_folds']}_f{i}"
        txt = bloques_texto(d, ACT)
        Ctr, Cva = sparse.load_npz(d / "C_tr.npz"), sparse.load_npz(d / "C_va.npz")
        assert Ctr.shape[0] == len(a) and Cva.shape[0] == len(b), f"la caché del fold {i} no corresponde"
        # control del bloque C armado de nuevo
        c_tr, c_va = bloque_c(dom, a, b, P["C"], GRUPOS)
        dif_c = max(abs(c_tr - Ctr).max() if c_tr.nnz or Ctr.nnz else 0.0, abs(c_va - Cva).max() if c_va.nnz or Cva.nnz else 0.0)
        assert c_tr.shape == Ctr.shape and c_va.shape == Cva.shape and dif_c <= 1e-9, f"el bloque C no coincide con la caché en el fold {i}"
        cb = b[comun[b]]
        # control de la referencia: A+B+C reentrenada reproduce los puntajes de la semana 12
        sel = np.sort(rng.choice(len(a), 6000, replace=False)) if prueba else np.arange(len(a))
        if not prueba:
            m = clone(clf).fit(hp.apilar([txt["A"][0], txt["B"][0], Ctr]), y[a])
            p_ref = m.predict_proba(hp.apilar([txt["A"][1], txt["B"][1], Cva]))[:, 1]
            dif_r = float(np.max(np.abs(p_ref - oof[b])))
            pr, ro = float(average_precision_score(y[cb], oof[cb])), float(roc_auc_score(y[cb], oof[cb]))
            dif_f = max(abs(pr - f12.loc[i, "pr_auc_comun"]), abs(ro - f12.loc[i, "roc_auc_comun"]))
            assert dif_r <= 1e-9 and dif_f <= 1e-9, f"la referencia no se reproduce en el fold {i}: {dif_r:.2e} / {dif_f:.2e}"
            controles.append({"fold": i, "dif_max_bloque_C": dif_c, "dif_max_puntajes_referencia": dif_r, "dif_metricas_semana12": dif_f})
            log.info(f"fold {i}: controles cumplidos (bloque C {dif_c:.1e} · puntajes de la referencia {dif_r:.1e})")
        else:
            controles.append({"fold": i, "dif_max_bloque_C": dif_c})
            log.info(f"fold {i} (prueba): bloque C {dif_c:.1e}; con {len(sel):,} filas de entrenamiento no se controla la referencia")
        cache_sin = {}
        for k, v in VARS.items():
            if v.get("sin_grupo"):
                g = v["sin_grupo"]
                if g not in cache_sin:
                    cache_sin[g] = bloque_c(dom, a, b, P["C"], [x for x in GRUPOS if x != g])
                partes_tr = [txt["A"][0], txt["B"][0], cache_sin[g][0]]
                partes_va = [txt["A"][1], txt["B"][1], cache_sin[g][1]]
            else:
                mapa = {"A": txt["A"], "B": txt["B"], "C": (Ctr, Cva)}
                partes_tr = [mapa[x][0] for x in v["bloques"]]
                partes_va = [mapa[x][1] for x in v["bloques"]]
            Xtr, Xva = hp.apilar(partes_tr), hp.apilar(partes_va)
            t0 = time.time()
            m = clone(clf).fit(Xtr[sel], y[a][sel])
            seg = round(time.time() - t0, 1)
            pred[k][b] = m.predict_proba(Xva)[:, 1]
            pv_cb, pr_ref = pred[k][cb], oof[cb]
            filas.append({"fold": i, "variante": k, "atributos": int(Xtr.shape[1]), "segundos": seg,
                          "pr_auc": float(average_precision_score(y[cb], pv_cb)), "roc_auc": float(roc_auc_score(y[cb], pv_cb)),
                          "pr_auc_referencia": float(average_precision_score(y[cb], pr_ref)),
                          "roc_auc_referencia": float(roc_auc_score(y[cb], pr_ref))})
            filas[-1]["dif_pr_auc"] = filas[-1]["pr_auc"] - filas[-1]["pr_auc_referencia"]
            filas[-1]["dif_roc_auc"] = filas[-1]["roc_auc"] - filas[-1]["roc_auc_referencia"]
            log.info(f"fold {i} · {k}: {Xtr.shape[1]:,} atributos · {seg:.0f} s · PR-AUC {filas[-1]['pr_auc']:.4f} "
                     f"(referencia {filas[-1]['pr_auc_referencia']:.4f})")
            del Xtr, Xva
        del txt, cache_sin

    folds = pd.DataFrame(filas)
    ev = comun & ~np.isnan(pred[next(iter(VARS))])
    tabla = []
    for k, v in VARS.items():
        fk = folds[folds.variante == k].sort_values("fold")
        dif = fk.dif_pr_auc.values
        lect, aporta, mejora = lectura(dif, H["regla"]) if len(dif) > 1 else ("una sola partición: sin lectura", {}, {})
        p = pred[k]
        ipr, iro, _ = ic_dif(y[ev], p[ev], oof[ev], grupos[ev], B, S)
        tabla.append({"variante": k, "retira": v["retira"], "atributos_medio": int(round(fk.atributos.mean())),
                      "segundos_medio": round(float(fk.segundos.mean()), 1),
                      "pr_auc_global": round(float(average_precision_score(y[ev], p[ev])), 4),
                      "roc_auc_global": round(float(roc_auc_score(y[ev], p[ev])), 4),
                      "dif_pr_auc_global": round(float(average_precision_score(y[ev], p[ev]) - average_precision_score(y[ev], oof[ev])), 4),
                      "dif_pr_auc_ic_inf": ipr[0], "dif_pr_auc_ic_sup": ipr[1],
                      "dif_roc_auc_global": round(float(roc_auc_score(y[ev], p[ev]) - roc_auc_score(y[ev], oof[ev])), 4),
                      "dif_roc_auc_ic_inf": iro[0], "dif_roc_auc_ic_sup": iro[1],
                      "folds_peores": int((dif < 0).sum()), "n_folds": int(len(dif)),
                      "dif_pr_auc_media_folds": round(float(dif.mean()), 4),
                      "dif_pr_auc_std_folds": round(float(dif.std(ddof=1)), 4) if len(dif) > 1 else None,
                      "lectura": lect, "regla_aporta": aporta, "regla_retirarlo_mejora": mejora})
        log.info(f"{k}: ΔPR-AUC {tabla[-1]['dif_pr_auc_global']:+.4f} [{ipr[0]}, {ipr[1]}] · ΔROC-AUC {tabla[-1]['dif_roc_auc_global']:+.4f} "
                 f"[{iro[0]}, {iro[1]}] · {tabla[-1]['folds_peores']} de {len(dif)} folds peores · {lect}")
    tab = pd.DataFrame(tabla)
    etiquetas = {"sin_A": "Sin A (palabras)", "sin_B": "Sin B (bigramas)", "sin_C": "Sin C (dominio)", "sin_texto": "Sin texto (solo C)",
                 "sin_C_nota": "C sin largo de la nota", "sin_C_paciente": "C sin paciente", "sin_C_servicio": "C sin servicio",
                 "sin_C_hospital": "C sin hospitalización", "sin_C_atencion": "C sin atención"}
    tab["etiqueta"] = tab.variante.map(etiquetas)

    # ---------- salidas
    tab.drop(columns=["regla_aporta", "regla_retirarlo_mejora"]).to_csv(salida / "semana13_ablacion.csv", index=False)
    folds.to_csv(salida / "semana13_ablacion_folds.csv", index=False)
    R = {"etapa": ETAPA, "version": VERSION, "generado": datetime.now().isoformat(timespec="seconds"), "prueba": prueba, "semilla": S,
         "sklearn": sklearn.__version__, "diseno": "config/semana13_ablacion.yaml", "huella_diseno": HUELLA, "rotulo": D["rotulo"],
         "protocolo": "StratifiedGroupKFold(5, shuffle=True, random_state=42) por subject_id en train; entrenan las filas de D2; se "
                      "evalúan las epicrisis de validación sin etiqueta dudosa; cada variante retira un componente y se reentrena; test sin medir",
         "referencia": {"pr_auc_global": round(float(average_precision_score(y[ev], oof[ev])), 4),
                        "roc_auc_global": round(float(roc_auc_score(y[ev], oof[ev])), 4)},
         "regla": H["regla"], "controles": controles, "filas_test_descartadas": n_test, "filas_evaluadas": int(ev.sum()),
         "remuestreos": B, "variantes": tabla, "segundos_corrida": round(time.time() - t_inicio, 1)}
    guardar_json(R, salida / "semana13_ablacion_resultados.json")
    figura(tab, folds, (salida / "figuras" if not prueba else salida) / "fig_semana13_ablacion.png")
    log.info(f"listo en {(time.time() - t_inicio) / 60:.1f} min → {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
