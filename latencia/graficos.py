# -*- coding: utf-8 -*-
"""Figuras del informe de latencia, a partir de los JSON de latencia/resultados. Uso: python -m latencia.graficos"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .comun import RESULTADOS  # noqa: E402

AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TEXTO, TEXTO2, REJILLA = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 200})

NOMBRES = {"variables_del_texto": "Variables tomadas del texto", "contrato": "Contrato de entrada",
           "tabla": "Tabla de entrada (pandas)", "bloque_A_palabras": "Bloque A: palabras",
           "bloque_B_bigramas": "Bloque B: bigramas", "bloque_C_dominio": "Bloque C: 18 variables y largo",
           "clasificador": "Regresión logística", "id_evento_anexo02": "Id. de Evento (Anexo N.° 02)",
           "codigos_cie": "Revisión de códigos CIE", "abrir_base": "Abrir la base SQLite",
           "guardar": "Guardar en la base"}


def _leer(nombre):
    return json.loads((RESULTADOS / nombre).read_text(encoding="utf-8"))


def etapas():
    d = _leer("etapas.json")["juegos"]
    claves = list(NOMBRES)[::-1]
    y = range(len(claves))
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    alto = 0.38
    for desp, juego, color, rotulo in ((alto / 2, "corto", AZUL, "Historia corta (mediana 1 000 caracteres)"),
                                       (-alto / 2, "largo", NARANJA, "Historia larga (mediana 9 877 caracteres)")):
        vals = [d[juego]["etapas_ms"][k]["p50"] for k in claves]
        ax.barh([i + desp for i in y], vals, height=alto - 0.04, color=color, label=rotulo)
        for i, v in zip(y, vals):
            if v >= 3:
                ax.text(v + 0.2, i + desp, f"{v:.1f}", va="center", fontsize=7.5, color=TEXTO)
    ax.set_yticks(list(y), [NOMBRES[k] for k in claves])
    ax.set_xlabel("Mediana del tiempo por historia clínica (ms)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "fig_etapas.png")
    plt.close(fig)


def carga():
    """Mediana de las repeticiones (carga_resumen.json) con su rango. Las latencias son censuradas: un punto en la
    línea del tiempo límite significa que el percentil fue mayor que 10 s."""
    d = _leer("carga_resumen.json")["configuraciones"]
    limite = 10_000
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.9))
    for (w, conf), color in zip(d.items(), (AZUL, NARANJA, AQUA)):
        tasas = [int(t) for t in conf]
        etiqueta = f"{w} proceso" + ("s" if int(w) > 1 else "")
        for q, estilo, mfc in (("p95", "-", color), ("p50", "--", "white")):
            med = [conf[str(t)][f"{q}_ms"] for t in tasas]
            y = [limite if m["censurado_mediana"] else m["mediana"] for m in med]
            a1.plot(tasas, y, estilo, color=color, lw=1.6, label=f"{etiqueta}, {q}")
            for t, yy, m in zip(tasas, y, med):
                a1.plot([t], [yy], "^" if m["censurado_mediana"] else "o", color=color, ms=4.5, mfc=mfc)
            if q == "p95":
                lo = [limite if m["min"] is None else m["min"] for m in med]
                hi = [limite if m["max"] is None else m["max"] for m in med]
                a1.fill_between(tasas, lo, hi, color=color, alpha=0.15, lw=0)
        r = [conf[str(t)]["rendimiento_rps"] for t in tasas]
        a2.errorbar(tasas, [x["mediana"] for x in r], yerr=[[x["mediana"] - x["min"] for x in r],
                    [x["max"] - x["mediana"] for x in r]], fmt="-o", color=color, ms=4, lw=1.6, capsize=2,
                    label=etiqueta)
    a1.axhline(limite, color=TEXTO2, lw=0.8, ls=":")
    a1.text(11, limite * 1.12, "tiempo límite (10 s); ▲ = mayor que el límite", fontsize=7, color=TEXTO2)
    a1.set_yscale("log")
    a1.set_ylim(top=limite * 2)
    a1.set_xlabel("Peticiones ofrecidas por segundo")
    a1.set_ylabel("Latencia (ms, escala log)")
    a1.legend(fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.62))
    lim = max(int(t) for t in next(iter(d.values())))
    a2.plot([0, lim], [0, lim], ":", color=TEXTO2, lw=1, label="Todo lo ofrecido")
    a2.set_xlabel("Peticiones ofrecidas por segundo")
    a2.set_ylabel("Respuestas correctas por segundo")
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "fig_carga.png")
    plt.close(fig)


def lotes():
    d = _leer("lotes.json")["tamanos"]
    tam = [int(t) for t in d]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.5))
    a1.plot(tam, [d[str(t)]["por_historia_ms"]["p50"] for t in tam], "-o", color=AZUL, ms=4)
    a1.set_xscale("log", base=2)
    a1.set_xticks(tam, [str(t) for t in tam])
    a1.set_xlabel("Historias por lote")
    a1.set_ylabel("Mediana por historia (ms)")
    a1.set_ylim(bottom=0)
    a2.plot(tam, [d[str(t)]["lote_ms"]["p95"] for t in tam], "-o", color=NARANJA, ms=4)
    a2.set_xscale("log", base=2)
    a2.set_xticks(tam, [str(t) for t in tam])
    a2.set_xlabel("Historias por lote")
    a2.set_ylabel("p95 del lote completo (ms)")
    a2.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "fig_lotes.png")
    plt.close(fig)


if __name__ == "__main__":
    etapas()
    lotes()
    carga()
    print("Figuras en latencia/resultados")
