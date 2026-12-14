# -*- coding: utf-8 -*-
"""
Une las repeticiones de la prueba de carga (latencia/resultados/carga_rep*.json) en carga_resumen.json.

Por número de procesos y escalón se da la mediana de las repeticiones y su rango (mínimo y máximo) de:
p50 y p95 de la latencia censurada (las peticiones sin respuesta correcta cuentan como mayores que el tiempo límite;
un percentil censurado se toma como infinito para la mediana y el rango), rendimiento, porcentaje de errores, CPU y
memoria del servicio, y CPU del cliente. También suma el reparto de errores de todas las repeticiones.

Uso:  python -m latencia.resumen_carga
"""
import json
import math

import numpy as np

from .comun import RESULTADOS, guardar


def _valor(lc, q):
    v = lc.get(f"p{q}")
    return math.inf if v is None else float(v)


def _mrm(vals):
    a = np.asarray(vals, dtype=float)
    m = float(np.median(a))
    f = (lambda x: None if math.isinf(x) else round(x, 2))
    return {"mediana": f(m), "min": f(float(a.min())), "max": f(float(a.max())),
            "censurado_mediana": math.isinf(m), "censurado_max": math.isinf(float(a.max()))}


def main():
    archivos = sorted(RESULTADOS.glob("carga_rep*.json"))
    reps = [json.loads(a.read_text(encoding="utf-8")) for a in archivos]
    salida = {"repeticiones": [a.name for a in archivos], "configuraciones": {}}
    for prueba0 in reps[0]["pruebas"]:
        w = prueba0["workers"]
        pruebas = [next(p for p in r["pruebas"] if p["workers"] == w) for r in reps]
        conf = {}
        for tasa in prueba0["escalones"]:
            esc = [p["escalones"][tasa] for p in pruebas]
            estados = {}
            for e in esc:
                for k, v in e["estados_error"].items():
                    estados[k] = estados.get(k, 0) + v
            conf[tasa] = {
                "p50_ms": _mrm([_valor(e["latencia_censurada_ms"], 50) for e in esc]),
                "p95_ms": _mrm([_valor(e["latencia_censurada_ms"], 95) for e in esc]),
                "p95_solo_correctas_ms": _mrm([e["latencia_ms"].get("p95", math.nan) for e in esc]),
                "rendimiento_rps": _mrm([e["rendimiento_rps"] for e in esc]),
                "errores_pct": _mrm([e["tasa_errores_pct"] for e in esc]),
                "cpu_nucleos_p50": _mrm([e["cpu_nucleos_p50"] for e in esc]),
                "memoria_mb_p50": _mrm([e["memoria_mb_p50"] for e in esc]),
                "cpu_cliente_nucleos_p50": _mrm([e["cpu_cliente_nucleos_p50"] for e in esc]),
                "cpu_cliente_nucleos_max": max(e["cpu_cliente_nucleos_max"] for e in esc),
                "enviadas": sum(e["enviadas"] for e in esc), "estados_error": estados,
            }
        salida["configuraciones"][str(w)] = conf
    print("Guardado en", guardar("carga_resumen.json", salida))
    for w, conf in salida["configuraciones"].items():
        for tasa, c in conf.items():
            def t(x):
                if x["censurado_mediana"]:
                    return ">10000"
                rango = f"{x['min']}-{'>10000' if x['censurado_max'] else x['max']}"
                return f"{x['mediana']} [{rango}]"
            print(f"w={w} tasa={tasa}: p50 {t(c['p50_ms'])} | p95 {t(c['p95_ms'])} | rps {t(c['rendimiento_rps'])} | "
                  f"err {t(c['errores_pct'])} {c['estados_error']} | cpu {c['cpu_nucleos_p50']['mediana']} | "
                  f"mem {c['memoria_mb_p50']['mediana']} | cliente {c['cpu_cliente_nucleos_p50']['mediana']}"
                  f"/{c['cpu_cliente_nucleos_max']}")


if __name__ == "__main__":
    main()
