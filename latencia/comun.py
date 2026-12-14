# -*- coding: utf-8 -*-
"""
Piezas comunes de las mediciones de latencia del detector (entregable de la semana 15).

Se mide el prototipo tal como corre en el servidor de demostración: el modelo que entrena prototipo.modelo_demo (el
mismo comando que ejecuta el contenedor al arrancar) y la misma secuencia que sigue la pantalla “Detectar” con una
historia clínica: variables tomadas del texto, contrato, modelo binario, propuesta del Id. de Evento y base SQLite.

No se usa ningún texto de MIMIC-IV. Hay dos juegos de historias clínicas inventadas:
  corto  las historias de la demostración, con su largo propio (mediana de unos 1 000 caracteres);
  largo  las mismas plantillas alargadas, con notas de evolución de otras historias inventadas, hasta un largo sorteado
         de una distribución log-normal. La log-normal se ajusta a la mediana y al rango intercuartílico del largo de
         las epicrisis del corpus (reportes/eda_resumen.json), para que el costo del texto sea el de una epicrisis
         real. Del corpus solo se toman esos tres percentiles; el texto sigue siendo inventado.
"""
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
# LATENCIA_RESULTADOS: otra carpeta de resultados, relativa a la raíz del repositorio (p. ej. la del servidor)
RESULTADOS = RAIZ / (os.environ.get("LATENCIA_RESULTADOS") or "latencia/resultados")
MODELOS = RAIZ / "latencia" / "_modelos"          # los .joblib y la base de prueba no van a git (.gitignore)
SEMILLA = 42
N_POOL = 2000                                     # historias inventadas de las que se arman los textos
Z75 = 0.6744897501960817                          # cuantil 0.75 de la normal estándar

_EVOLUCION = re.compile(r"Evolución en la hospitalización: (.*?)\n\n", re.S)


def preparar_entorno():
    """Mismas variables que el contenedor (compose.vps.yml): carpeta propia y modo servidor."""
    os.environ["PROTOTIPO_DATOS"] = str(MODELOS)
    os.environ["PROTOTIPO_SERVIDOR"] = "1"
    for v in ("PROTOTIPO_MODELO", "PROTOTIPO_MODELO_SHA256"):
        os.environ.pop(v, None)
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    MODELOS.mkdir(parents=True, exist_ok=True)
    RESULTADOS.mkdir(parents=True, exist_ok=True)


def asegurar_modelos():
    """Entrena los dos modelos de demostración si faltan y devuelve sus fichas y tamaños."""
    from prototipo import anexo02_texto, modelo_demo, rutas
    principal = rutas.ruta_modelo_demo()
    companero = anexo02_texto.ruta_companero(principal)
    registro = MODELOS / "entrenamiento.json"
    if not (principal.exists() and companero.exists()):
        t0 = time.perf_counter()
        modelo_demo.main()
        registro.write_text(json.dumps({"segundos": round(time.perf_counter() - t0, 2)}), encoding="utf-8")
    salida = {}
    for p in (principal, companero):
        ficha = json.loads(p.with_suffix(".ficha.json").read_text(encoding="utf-8"))
        salida[p.stem] = {"sha256": ficha["sha256"], "bytes": p.stat().st_size, "fecha": ficha.get("fecha"),
                          "filas": ficha.get("filas"), "entorno": ficha.get("entorno")}
    if registro.exists():
        salida["entrenamiento_segundos"] = json.loads(registro.read_text(encoding="utf-8"))["segundos"]
    return salida


def lognormal_eda():
    """Parámetros de la log-normal del largo (caracteres), ajustada a la mediana y al rango intercuartílico."""
    ruta = RAIZ / "reportes" / "eda_resumen.json"
    d = json.loads(ruta.read_text(encoding="utf-8"))["descriptivas"]["largo_caracteres"]
    mu = float(np.log(d["50%"]))
    sigma = float((np.log(d["75%"]) - np.log(d["25%"])) / (2 * Z75))
    return {"mu": mu, "sigma": sigma, "min": float(d["min"]), "max": float(d["max"]),
            "corpus": {k: d[k] for k in ("count", "mean", "std", "min", "25%", "50%", "75%", "max")},
            "ajuste": {"media": float(np.exp(mu + sigma ** 2 / 2)),
                       "desv": float(np.exp(mu + sigma ** 2 / 2) * np.sqrt(np.exp(sigma ** 2) - 1))}}


def textos(juego, n, semilla=SEMILLA):
    """Lista de (identificador, texto) del juego pedido ("corto" o "largo")."""
    from prototipo import modelo_demo
    pool = modelo_demo.generar_epicrisis(n=N_POOL, semilla=semilla).text.tolist()
    rng = np.random.default_rng(semilla + 1)
    idx = rng.choice(len(pool), size=n, replace=n > len(pool))
    if juego == "corto":
        return [(f"C-{i:04d}", pool[j]) for i, j in enumerate(idx)]
    if juego != "largo":
        raise ValueError(juego)
    p = lognormal_eda()
    largos = np.clip(np.exp(rng.normal(p["mu"], p["sigma"], size=n)), p["min"], p["max"]).astype(int)
    evol = [m.group(1) for m in (_EVOLUCION.search(t) for t in pool) if m]
    salida = []
    for i, (j, objetivo) in enumerate(zip(idx, largos)):
        base = pool[j]
        corte = base.index("Diagnóstico de alta:")
        partes, largo, dia = [], len(base), 2
        while largo < objetivo:
            frag = f"Nota de evolución, día {dia}: {evol[int(rng.integers(len(evol)))]}\n\n"
            partes.append(frag)
            largo += len(frag)
            dia += 1
        salida.append((f"L-{i:04d}", base[:corte] + "".join(partes) + base[corte:]))
    return salida


def resumen(valores_ms):
    a = np.asarray(valores_ms, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "media": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3)}


def resumen_censurado(validas_ms, n_sin_respuesta, limite_ms):
    """Percentiles de todas las peticiones enviadas, con las que no tuvieron respuesta válida contadas como de duración
    desconocida pero mayor que el tiempo límite. Si un percentil cae en esa zona, se informa como None y
    "censurado": True (léase “mayor que el límite”)."""
    v = sorted(float(x) for x in validas_ms) + [float("inf")] * int(n_sin_respuesta)
    if not v:
        return {"n": 0}
    salida = {"n": len(v), "limite_ms": limite_ms}
    for q in (50, 95, 99):
        pos = (len(v) - 1) * q / 100
        lo, hi = int(np.floor(pos)), int(np.ceil(pos))
        if v[hi] == float("inf"):
            salida[f"p{q}"], salida[f"p{q}_censurado"] = None, True
        else:
            salida[f"p{q}"] = round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 3)
    return salida


def largos(lista):
    a = np.asarray([len(t) for _, t in lista], dtype=float)
    return {"n": int(a.size), "p25": int(np.percentile(a, 25)), "p50": int(np.percentile(a, 50)),
            "p75": int(np.percentile(a, 75)), "p95": int(np.percentile(a, 95)), "max": int(a.max())}


def _cpu():
    if Path("/proc/cpuinfo").exists():                   # Linux (el servidor): nombre del procesador sin PowerShell
        for linea in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if linea.startswith("model name"):
                return linea.split(":", 1)[1].strip()
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or platform.processor()
    except (OSError, subprocess.SubprocessError):
        return platform.processor()


def _gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=20)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _limites_contenedor():
    """Límites de CPU y de memoria del contenedor (cgroup v2), si los hay. Fuera de un contenedor devuelve None."""
    def leer(nombre):
        ruta = Path("/sys/fs/cgroup") / nombre
        return ruta.read_text().strip() if ruta.exists() else None
    cpu, mem = leer("cpu.max"), leer("memory.max")
    if cpu is None and mem is None:
        return None
    nucleos = None
    if cpu and not cpu.startswith("max"):
        cuota, periodo = cpu.split()
        nucleos = round(int(cuota) / int(periodo), 2)
    return {"nucleos": nucleos, "memoria_mib": None if mem in (None, "max") else round(int(mem) / 2 ** 20)}


def entorno():
    import pandas
    import psutil
    import sklearn
    bateria = psutil.sensors_battery()
    frec = psutil.cpu_freq()
    try:
        commit = subprocess.run(["git", "-C", str(RAIZ), "describe", "--always", "--dirty", "--abbrev=7"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"fecha": time.strftime("%Y-%m-%dT%H:%M:%S"), "cpu": _cpu(), "nucleos_fisicos": psutil.cpu_count(False),
            "nucleos_logicos": psutil.cpu_count(True), "gpu_no_usada": _gpu(), "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1),
            "frecuencia_mhz": round(frec.current) if frec else None,
            "enchufado": bateria.power_plugged if bateria else None, "sistema": platform.platform(),
            "python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pandas.__version__, "commit": commit, "limites_contenedor": _limites_contenedor()}


def guardar(nombre, datos):
    ruta = RESULTADOS / nombre
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta.relative_to(RAIZ).as_posix()
