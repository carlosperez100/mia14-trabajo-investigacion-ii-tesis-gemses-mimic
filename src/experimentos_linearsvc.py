# -*- coding: utf-8 -*-
"""
Regresión logística frente a LinearSVC con los mismos atributos (diseño en config/logistica_vs_linearsvc.yaml, escrito y
guardado en la rama antes de correr).

En la semana 3, la logística TF-IDF superó en el test al LinearSVC de la Tesis I, pero con atributos distintos. Aquí los dos
clasificadores reciben, en cada fold, la misma matriz de atributos: la de la configuración actual de la tesis.

  referencia     D2 con A+B+C y regresión logística (liblinear, balanced, C 1.0; A y B 20 000/3; sublinear_tf). Puntaje:
                 predict_proba.
  svc_c1         LinearSVC con C 1.0 y pesos balanceados, como el de la Tesis I. Puntaje: decision_function.
  svc_c_interno  LinearSVC con pesos balanceados y C elegido en 3 folds internos por paciente, dentro de las filas de
                 entrenamiento del fold, con la PR-AUC. Puntaje: decision_function.

Datos y partición: los de src/experimentos_hp.py (los 5 folds del proyecto, StratifiedGroupKFold por paciente, semilla 42;
entrenan las filas de D2; la PR-AUC se mide en las epicrisis de validación sin etiqueta dudosa). Usa la caché de conteos de los
5 folds de confirmación (data/interim/cache_hp/confirmacion_k5_f*). El test no se mide: sus filas se cargan con el dataset y se
descartan antes de cualquier cálculo. No lee la revisión ciega.
Control: la referencia reproduce, fold por fold, la confirmación de la semana 8 (reportes/hp_pruning_resultados.json).
Regla: la de las semanas 7 y 8 (al menos 4 de 5 folds mejores y mejora media mayor que 1 desviación estándar de las diferencias).

Salidas: logs/experimentos_linearsvc_<fecha>.log · reportes/linearsvc_folds.csv · reportes/linearsvc_busqueda_c.csv ·
         reportes/linearsvc_resultados.json · reportes/figuras/fig_linearsvc_folds.png
         Fuera de git: los puntajes de validación de cada fold en data/interim/linearsvc_puntajes_f<i>.npz
Uso:  python src/experimentos_linearsvc.py            (requiere la caché de python src/experimentos_hp.py --solo-conteos)
      python src/experimentos_linearsvc.py --prueba   (un fold y una muestra de filas; escribe en data/interim/prueba_linearsvc)
Si la corrida se interrumpe, al repetirla se toman de data/interim/linearsvc_folds.json los folds ya evaluados.
"""
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

import experimentos_hp as hp
import variables_dominio
import variantes_datos as vd
from experimentos_semana11 import bloque_c, bloques_texto
from utils import INTERIM, PROCESSED, RAIZ, REPORTES, cargar_config, guardar_json, logger

ETAPA = "experimentos_linearsvc"
VERSION = 1                      # cambia si cambia el cálculo: invalida la caché de folds
EXPERIMENTOS = ("referencia", "svc_c1", "svc_c_interno")
ETIQUETAS = {"referencia": "Referencia (logística A+B+C)", "svc_c1": "LinearSVC, C 1.0",
             "svc_c_interno": "LinearSVC, C elegido en folds internos"}


# ---------------------------------------------------------------- LinearSVC
def ajustar_svc(C, X, y, Q):
    """LinearSVC con los valores comunes del diseño. Devuelve el modelo, los avisos de convergencia y las iteraciones."""
    m = LinearSVC(C=float(C), class_weight=Q["class_weight"], loss=Q["loss"], penalty=Q["penalty"], dual=Q["dual"],
                  fit_intercept=Q["fit_intercept"], intercept_scaling=Q["intercept_scaling"], tol=Q["tol"],
                  max_iter=Q["max_iter"], random_state=Q["random_state"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m.fit(X, y)
    avisos = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return m, int(avisos), int(np.max(m.n_iter_))


def elegir_c(Xtr, y_tr, g_tr, E, Q, semilla):
    """C de la grilla con mayor PR-AUC media en los folds internos (por paciente); si dos empatan, el menor."""
    filas = []
    sgk = StratifiedGroupKFold(n_splits=E["folds_internos"], shuffle=True, random_state=semilla)
    for j, (ia, ib) in enumerate(sgk.split(Xtr, y_tr, groups=g_tr), 1):
        assert not set(g_tr[ia]) & set(g_tr[ib]), "fuga de pacientes en un fold interno"
        for C in E["grilla_C"]:
            t0 = time.time()
            m, av, it = ajustar_svc(C, Xtr[ia], y_tr[ia], Q)
            filas.append({"fold_interno": j, "C": float(C), "pr_auc": float(average_precision_score(y_tr[ib], m.decision_function(Xtr[ib]))),
                          "avisos_convergencia": av, "iteraciones": it, "segundos": round(time.time() - t0, 1)})
    t = pd.DataFrame(filas)
    media = t.groupby("C").pr_auc.mean()
    mejor = media.max()
    elegido = float(min(c for c in media.index if media[c] >= mejor - 1e-12))
    return elegido, t, media


# ---------------------------------------------------------------- métricas
def metricas(yb, s, cb, corte):
    yc, sc = yb[cb], s[cb]
    pred = sc >= corte
    return {"pr_auc_comun": float(average_precision_score(yc, sc)), "roc_auc_comun": float(roc_auc_score(yc, sc)),
            "pr_auc_completa": float(average_precision_score(yb, s)),
            "sensibilidad_corte_natural": float((pred & (yc == 1)).sum() / (yc == 1).sum()),
            "especificidad_corte_natural": float((~pred & (yc == 0)).sum() / (yc == 0).sum())}


# ---------------------------------------------------------------- figura
def figura(folds, ruta):
    tab = pd.DataFrame(folds).pivot(index="fold", columns="experimento", values="pr_auc_comun")
    estilos = {"referencia": dict(color="#4a4a4a", marker="o"), "svc_c1": dict(color="#1f77b4", marker="s"),
               "svc_c_interno": dict(color="#d62728", marker="^")}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for e in [x for x in EXPERIMENTOS if x in tab]:
        ax.plot(tab.index, tab[e], label=ETIQUETAS[e], linewidth=1.6, **estilos[e])
    ax.set_xticks(tab.index)
    ax.set_xlabel("Fold de validación (5 folds por paciente, solo train)")
    ax.set_ylabel("PR-AUC sin etiqueta dudosa")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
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
    D = yaml.safe_load((RAIZ / "config" / "logistica_vs_linearsvc.yaml").read_text(encoding="utf-8"))["logistica_vs_linearsvc"]
    X1, XI, Q, REGLA = D["experimentos"]["svc_c1"], D["experimentos"]["svc_c_interno"], D["experimentos"]["comunes"], D["regla"]
    assert D["variante"] == H["variante"] and D["n_folds"] == H["n_folds_confirmacion"] and D["test"] is False
    assert D["referencia"] == "actual" and D["puntaje_linearsvc"] == "decision_function"
    assert REGLA == H["regla"], "la regla de logistica_vs_linearsvc.yaml debe ser la de config.yaml (hiperparametros.regla)"
    # huella del diseño: si cambia cualquier valor del diseño, la caché de folds no se reutiliza
    HUELLA = hashlib.sha256(json.dumps(D, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    ACT = hp.actual(P)
    clf = hp.modelo_oficial(ACT, P, S, H["modelo"]).named_steps["clf"]
    log.info(f"diseño config/logistica_vs_linearsvc.yaml · huella {HUELLA}")
    log.info(f"referencia: D2 con A+B+C · {hp.texto_prm(ACT)} · clasificador {clf}")
    log.info(f"svc_c1: LinearSVC C {X1['C']} · svc_c_interno: grilla {XI['grilla_C']}, {XI['folds_internos']} folds internos · "
             f"comunes {Q}")
    log.info(f"REGLA (semanas 7 y 8): al menos {REGLA['folds_mejores_minimo']} de 5 folds mejores y mejora media mayor que "
             f"{REGLA['desviaciones_minimas']} desviación estándar de las diferencias por fold · el test no se mide")

    # ---------- datos: los mismos pasos de experimentos_hp.py; las filas de test se descartan sin usarse. No se carga el texto:
    # los atributos vienen de la caché de conteos, y aquí solo se usan la partición, la etiqueta y el paciente (mismo orden de filas)
    df = pd.read_parquet(PROCESSED / "dataset.parquet", columns=["note_id", "subject_id", "hadm_id", "y", "epoca", "split"])
    df, _ = variables_dominio.calcular(df, log)
    df = vd.marcar(df, log)
    tr = df[df.split == "train"].reset_index(drop=True)
    n_test = int((df.split == "test").sum())
    del df
    usar = vd.filas_de_entrenamiento(tr, H["variante"]).values
    comun = ~(tr.negativa_dudosa | tr.positiva_dudosa).values
    y, grupos = tr.y.values.astype(int), tr.subject_id.values
    log.info(f"train {len(tr):,} (entrenan {usar.sum():,} filas de D2; evaluación común {comun.sum():,}) · "
             f"{n_test:,} filas de test descartadas sin usarse")
    part = {}
    for i, (a, b) in enumerate(StratifiedGroupKFold(n_splits=D["n_folds"], shuffle=True, random_state=S).split(tr, tr.y, groups=grupos), 1):
        assert not set(grupos[a]) & set(grupos[b]), f"fuga de pacientes en el fold {i}"
        part[i] = (a[usar[a]], b)
    del tr

    # ---------- control: la referencia de la semana 8, fold por fold
    s8 = json.loads((REPORTES / "hp_pruning_resultados.json").read_text(encoding="utf-8"))
    ref_s8 = {int(f["particion"].rsplit("_f", 1)[1]): f["pr_auc_comun"] for f in s8["confirmacion_5_folds"]["actual"]["folds"]}

    rng = np.random.default_rng(S)
    if prueba:
        part = {1: part[1]}
    salida = INTERIM / "prueba_linearsvc" if prueba else REPORTES
    memo_f = INTERIM / ("prueba_linearsvc_folds.json" if prueba else "linearsvc_folds.json")
    memo = json.loads(memo_f.read_text(encoding="utf-8")) if memo_f.exists() and not prueba else {}
    folds, busqueda = [], []
    for i, (a, b) in part.items():
        k = json.dumps({"v": VERSION, "diseno": HUELLA, "fold": i})
        if k in memo:
            folds += memo[k]["folds"]
            busqueda += memo[k]["busqueda"]
            log.info(f"fold {i}: tomado de la caché")
            continue
        d = INTERIM / "cache_hp" / f"confirmacion_k{D['n_folds']}_f{i}"
        assert (d / "listo.json").exists(), f"falta la caché {d}; correr python src/experimentos_hp.py --solo-conteos"
        listo = json.loads((d / "listo.json").read_text(encoding="utf-8"))
        assert listo["filas_train"] == len(a) and listo["filas_validacion"] == len(b), f"la caché del fold {i} no corresponde"
        if prueba:                                   # muestra de filas para revisar el flujo
            ftr, fva = np.sort(rng.choice(len(a), 4000, replace=False)), np.sort(rng.choice(len(b), 2000, replace=False))
            a, b = a[ftr], b[fva]
            Ttr, Tva = bloques_texto(d, ACT, filas_tr=ftr, filas_va=fva)
            Ctr, Cva = bloque_c(d, ftr, fva)
            Xtr, Xva = hp.apilar([Ttr, Ctr]), hp.apilar([Tva, Cva])
            del Ttr, Tva, Ctr, Cva
        else:
            Xtr, Xva, _ = hp.matrices(d, ACT)        # la misma matriz para los tres clasificadores
        y_tr, yb, cb, g_tr = y[a], y[b], comun[b], grupos[a]
        assert comun[a].all(), "las filas de entrenamiento de D2 no deben tener etiqueta dudosa"
        log.info(f"fold {i}: {Xtr.shape[0]:,} filas de entrenamiento × {Xtr.shape[1]:,} atributos · {len(b):,} de validación "
                 f"({int(cb.sum()):,} sin etiqueta dudosa)")
        base = {"fold": i, "filas_entrenamiento": int(len(a)), "filas_validacion": int(len(b)),
                "filas_validacion_comun": int(cb.sum()), "n_atributos": int(Xtr.shape[1])}
        puntajes, fold_filas, fold_busq = {}, [], []

        # referencia
        t0 = time.time()
        s = clone(clf).fit(Xtr, y_tr).predict_proba(Xva)[:, 1]
        puntajes["referencia"] = s
        f = {**base, "experimento": "referencia", **metricas(yb, s, cb, 0.5), "segundos": round(time.time() - t0, 1)}
        if not prueba:
            f["control_semana8"] = ref_s8[i]
            f["control_dif"] = abs(f["pr_auc_comun"] - ref_s8[i])
            assert f["control_dif"] <= 1e-9, f"la referencia no reproduce la semana 8 en el fold {i}: {f['control_dif']:.2e}"
        fold_filas.append(f)

        # LinearSVC con C 1.0
        t0 = time.time()
        m, av, it = ajustar_svc(X1["C"], Xtr, y_tr, Q)
        s = m.decision_function(Xva)
        puntajes["svc_c1"] = s
        fold_filas.append({**base, "experimento": "svc_c1", **metricas(yb, s, cb, 0.0), "C": float(X1["C"]),
                           "avisos_convergencia": av, "iteraciones": it, "segundos": round(time.time() - t0, 1)})

        # LinearSVC con C elegido en folds internos
        t0 = time.time()
        C_el, tb, media = elegir_c(Xtr, y_tr, g_tr, XI, Q, S)
        m, av, it = ajustar_svc(C_el, Xtr, y_tr, Q)
        s = m.decision_function(Xva)
        puntajes["svc_c_interno"] = s
        borde = C_el in (min(XI["grilla_C"]), max(XI["grilla_C"]))
        fold_filas.append({**base, "experimento": "svc_c_interno", **metricas(yb, s, cb, 0.0), "C": C_el, "C_en_borde": bool(borde),
                           "avisos_convergencia": av, "avisos_convergencia_busqueda": int(tb.avisos_convergencia.sum()),
                           "iteraciones": it, "segundos": round(time.time() - t0, 1)})
        fold_busq = [{"fold": i, **r} for r in tb.to_dict("records")]
        log.info(f"fold {i} · C elegido {C_el} (PR-AUC interna media por C: "
                 + ", ".join(f"{c}: {v:.4f}" for c, v in media.items()) + (") · EN BORDE DE LA GRILLA" if borde else ")"))

        # descriptivos: Spearman con la referencia
        for r in fold_filas:
            e = r["experimento"]
            r["spearman_con_referencia"] = 1.0 if e == "referencia" else float(spearmanr(puntajes["referencia"][cb], puntajes[e][cb]).statistic)
            log.info(f"fold {i} · {e}: PR-AUC {r['pr_auc_comun']:.6f} · ROC-AUC {r['roc_auc_comun']:.6f} · "
                     f"sens/esp corte natural {r['sensibilidad_corte_natural']:.4f}/{r['especificidad_corte_natural']:.4f} · "
                     f"Spearman {r['spearman_con_referencia']:.4f} · {r['segundos']:.0f} s"
                     + (f" · control semana 8 {r['control_dif']:.1e}" if "control_dif" in r else "")
                     + (f" · avisos de convergencia {r['avisos_convergencia']}" if r.get("avisos_convergencia") else ""))
        folds += fold_filas
        busqueda += fold_busq
        if not prueba:
            np.savez_compressed(INTERIM / f"linearsvc_puntajes_f{i}.npz", filas_validacion=b, y=yb, comun=cb,
                                **{e: puntajes[e] for e in EXPERIMENTOS})
            memo[k] = {"folds": fold_filas, "busqueda": fold_busq}
            memo_f.write_text(json.dumps(memo), encoding="utf-8")
        del Xtr, Xva

    # ---------- resumen y regla
    tab = pd.DataFrame(folds)
    salida.mkdir(parents=True, exist_ok=True)
    tab.to_csv(salida / "linearsvc_folds.csv", index=False)
    pd.DataFrame(busqueda).to_csv(salida / "linearsvc_busqueda_c.csv", index=False)
    resumen = {}
    for e in EXPERIMENTOS:
        t = tab[tab.experimento == e].sort_values("fold")
        resumen[e] = {m: {"media": round(float(t[m].mean()), 6), "std": round(float(t[m].std(ddof=1)), 6) if len(t) > 1 else 0.0}
                      for m in ("pr_auc_comun", "roc_auc_comun", "pr_auc_completa", "sensibilidad_corte_natural",
                                "especificidad_corte_natural", "spearman_con_referencia")}
        resumen[e]["segundos"] = round(float(t.segundos.sum()), 1)
        if e != "referencia":
            resumen[e]["C_por_fold"] = [float(x) for x in t.C]
            resumen[e]["avisos_convergencia"] = int(t.avisos_convergencia.sum()) + (int(t.avisos_convergencia_busqueda.sum())
                                                                                    if "avisos_convergencia_busqueda" in t and e == "svc_c_interno" else 0)
            if e == "svc_c_interno":
                resumen[e]["folds_con_C_en_borde"] = int(t.C_en_borde.sum())
    ref = tab[tab.experimento == "referencia"].sort_values("fold")
    reglas = {}
    for e in EXPERIMENTOS[1:]:
        t = tab[tab.experimento == e].sort_values("fold")
        dif = t.pr_auc_comun.values - ref.pr_auc_comun.values
        reglas[e] = hp.regla_de_decision(dif, REGLA) if len(dif) > 1 else {"diferencias_por_fold": dif.round(6).tolist()}
        reglas[e]["folds_por_debajo"] = int((dif < 0).sum())
        reglas[e]["roc_auc_diferencias_por_fold"] = [round(float(x), 6) for x in t.roc_auc_comun.values - ref.roc_auc_comun.values]
        log.info(f"{e}: diferencias de PR-AUC por fold {reglas[e]['diferencias_por_fold']} · "
                 f"cumple la regla: {reglas[e].get('adopta_candidata')}")
    candidatos = [e for e in reglas if reglas[e].get("adopta_candidata")]
    decision = (f"candidato(s) del curso: {', '.join(candidatos)}; no reemplaza a la logística en la tesis (Enmienda 7, sección 2.5) "
                "y su test se mide después del contraste de la HE1, como análisis no prerregistrado" if candidatos
                else "ningún LinearSVC cumple la regla; se mantiene la referencia")
    log.info(f"DECISIÓN: {decision}")
    R = {"etapa": ETAPA, "generado": datetime.now().isoformat(timespec="seconds"), "prueba": prueba, "semilla": S,
         "sklearn": sklearn.__version__, "diseno": "config/logistica_vs_linearsvc.yaml", "huella_diseno": HUELLA, "referencia": ACT,
         "linearsvc_comunes": Q, "grilla_C": XI["grilla_C"],
         "protocolo": "StratifiedGroupKFold(5, shuffle=True, random_state=42) por subject_id en train (los folds de las semanas 5 a 8); "
                      "entrenan las filas de D2; la misma matriz de atributos para los tres clasificadores; métrica: PR-AUC en las "
                      "epicrisis de validación sin etiqueta dudosa, con predict_proba en la logística y decision_function en el "
                      "LinearSVC; test sin medir",
         "filas_test_descartadas": n_test, "resumen": resumen, "regla": reglas, "decision": decision,
         "segundos_corrida": round(time.time() - t_inicio, 1)}
    guardar_json(R, salida / "linearsvc_resultados.json")
    figura(folds, (salida / "figuras" / "fig_linearsvc_folds.png") if not prueba else salida / "fig_linearsvc_folds.png")
    log.info(f"listo en {(time.time() - t_inicio) / 60:.1f} min → {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
