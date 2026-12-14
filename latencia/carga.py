# -*- coding: utf-8 -*-
"""
Prueba de carga del servicio mínimo (latencia.servicio_minimo) con tasa de llegada fija, en escalones de 10, 15, 20,
25, 30, 50, 75 y 100 peticiones por segundo, 20 segundos cada uno. El cliente es asíncrono (aiohttp) y corre en la
misma máquina que el servicio. Antes de los escalones se envían 5 s a 10 peticiones por segundo que no se cuentan
(calentamiento).

Cada petición se programa a su hora, t0 + i/tasa, sin esperar a las anteriores (llegada abierta y regular, no al
azar). Por escalón se registran:
  latencia_ms              desde la hora programada hasta el fin de la respuesta, solo de las respuestas correctas;
                           incluye la espera en cola aunque el cliente se atrase al enviar
  latencia_censurada_ms    lo mismo, contando también las peticiones sin respuesta correcta como mayores que el
                           tiempo límite (un percentil que cae en esa zona se informa como censurado)
  tiempo_desde_envio_ms    desde el envío real hasta el fin de la respuesta
  rendimiento_rps          respuestas correctas por segundo
  tasa_errores_pct         estado distinto de 200, tiempo agotado (10 s) o fallo al conectar, con su reparto
  cpu y memoria            del servicio (núcleos ocupados y memoria de trabajo de todos sus procesos) y CPU del cliente

  --workers 1 4     procesos del servidor que se prueban (uno después del otro)
  --robustez        además, una corrida con entradas inválidas mezcladas y casos límite de largo
  --salida          nombre del archivo de resultados en latencia/resultados/

Uso:  python -m latencia.carga --workers 1 4 --robustez --salida carga_rep1.json
"""
import argparse
import asyncio
import json
import subprocess
import sys
import threading
import time

import aiohttp
import numpy as np
import psutil

from .comun import (RAIZ, SEMILLA, asegurar_modelos, entorno, guardar, largos, preparar_entorno, resumen,
                    resumen_censurado, textos)

PUERTO = 8765
URL = f"http://127.0.0.1:{PUERTO}"
ESCALONES = [10, 15, 20, 25, 30, 50, 75, 100]
DURACION = 20
TIEMPO_LIMITE = 10
CALENTAMIENTO_S = 5


def levantar(workers):
    cmd = [sys.executable, "-m", "uvicorn", "latencia.servicio_minimo:app", "--host", "127.0.0.1", "--port", str(PUERTO),
           "--workers", str(workers), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, cwd=RAIZ, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    import urllib.request
    fin = time.time() + 120
    while time.time() < fin:
        try:
            with urllib.request.urlopen(URL + "/salud", timeout=2) as r:
                if r.status == 200:
                    time.sleep(2 if workers > 1 else 0.5)      # que todos los procesos terminen de abrir el modelo
                    return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("El servicio no respondió: " + proc.stderr.read().decode(errors="replace")[-2000:])


def bajar(proc):
    try:
        padre = psutil.Process(proc.pid)
        for h in padre.children(recursive=True):
            h.kill()
        padre.kill()
    except psutil.NoSuchProcess:
        pass
    proc.wait(timeout=30)


class Monitor(threading.Thread):
    """Muestrea cada 0.5 s la CPU (en núcleos ocupados) y la memoria del servidor y de sus procesos hijos, y la CPU del
    proceso cliente."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.padre, self.parar, self.cpu, self.mem = psutil.Process(pid), threading.Event(), [], []
        self.cliente, self.cpu_cliente = psutil.Process(), []
        self.cliente.cpu_percent(None)

    def run(self):
        procs = {}
        while not self.parar.is_set():
            try:
                actuales = [self.padre] + self.padre.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            cpu = mem = 0.0
            for p in actuales:
                try:
                    if p.pid not in procs:
                        procs[p.pid] = p
                        p.cpu_percent(None)
                        continue
                    cpu += procs[p.pid].cpu_percent(None)
                    mem += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            self.cpu.append(cpu / 100)
            self.mem.append(mem / 2 ** 20)
            self.cpu_cliente.append(self.cliente.cpu_percent(None) / 100)
            time.sleep(0.5)


async def _enviar(sesion, cuerpo, programado, crudo=False):
    loop = asyncio.get_running_loop()
    await asyncio.sleep(max(0.0, programado - loop.time()))
    inicio = loop.time()
    try:
        kw = {"data": cuerpo, "headers": {"Content-Type": "application/json"}} if crudo else {"json": cuerpo}
        async with sesion.post(URL + "/detectar", timeout=aiohttp.ClientTimeout(total=TIEMPO_LIMITE), **kw) as r:
            await r.read()
            estado = r.status
    except asyncio.TimeoutError:
        estado = "tiempo_agotado"
    except aiohttp.ClientError as e:
        estado = type(e).__name__
    fin = loop.time()
    return {"programado": programado, "inicio": inicio, "fin": fin, "estado": estado}


async def escalon(cuerpos, tasa, duracion, tipos=None):
    """Envía tasa*duracion peticiones a hora fija. tipos: lista paralela a cuerpos con la clase de cada entrada."""
    loop = asyncio.get_running_loop()
    n = int(tasa * duracion)
    conector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conector) as sesion:
        t0 = loop.time() + 0.5
        tareas = []
        for i in range(n):
            c = cuerpos[i % len(cuerpos)]
            crudo = isinstance(c, str)
            tareas.append(_enviar(sesion, c, t0 + i / tasa, crudo))
        res = await asyncio.gather(*tareas)
    for i, r in enumerate(res):
        r["tipo"] = tipos[i % len(tipos)] if tipos else "valida"
    return t0, res


def resumir(t0, res, esperado=200):
    ok = [r for r in res if r["estado"] == esperado]
    errores = [r for r in res if r["estado"] != esperado]
    fin = max(r["fin"] for r in res)
    lat = [(r["fin"] - r["programado"]) * 1000 for r in ok]
    serv = [(r["fin"] - r["inicio"]) * 1000 for r in ok]
    estados = {}
    for r in errores:
        estados[str(r["estado"])] = estados.get(str(r["estado"]), 0) + 1
    return {"enviadas": len(res), "correctas": len(ok), "errores": len(errores),
            "tasa_errores_pct": round(100 * len(errores) / len(res), 2), "estados_error": estados,
            "rendimiento_rps": round(len(ok) / (fin - t0), 2), "latencia_ms": resumen(lat),
            "latencia_censurada_ms": resumen_censurado(lat, len(errores), TIEMPO_LIMITE * 1000),
            "tiempo_desde_envio_ms": resumen(serv)}


def esperar_desagote():
    import urllib.request
    fin = time.time() + 120
    while time.time() < fin:
        a = time.time()
        try:
            with urllib.request.urlopen(URL + "/salud", timeout=5):
                pass
            if time.time() - a < 0.2:
                break
        except OSError:
            pass
        time.sleep(1)
    time.sleep(3)


def cuerpos_largos(n, semilla):
    return [{"id_epicrisis": i, "texto": t, "codigos_cie": ["I10", "E11.9"], "version_cie": 10}
            for i, t in textos("largo", n, semilla=semilla)]


def prueba_escalones(workers, cuerpos):
    proc = levantar(workers)
    salida = {"workers": workers, "calentamiento_s": CALENTAMIENTO_S, "escalones": {}}
    try:
        asyncio.run(escalon(cuerpos, 10, CALENTAMIENTO_S))        # calentamiento, no se cuenta
        esperar_desagote()
        for tasa in ESCALONES:
            mon = Monitor(proc.pid)
            mon.start()
            t0, res = asyncio.run(escalon(cuerpos, tasa, DURACION))
            mon.parar.set()
            mon.join()
            r = resumir(t0, res)
            r["cpu_nucleos_p50"] = round(float(np.percentile(mon.cpu, 50)), 2) if mon.cpu else None
            r["cpu_nucleos_max"] = round(float(max(mon.cpu)), 2) if mon.cpu else None
            r["memoria_mb_max"] = round(float(max(mon.mem)), 1) if mon.mem else None
            r["memoria_mb_p50"] = round(float(np.percentile(mon.mem, 50)), 1) if mon.mem else None
            r["cpu_cliente_nucleos_p50"] = round(float(np.percentile(mon.cpu_cliente, 50)), 2) if mon.cpu_cliente else None
            r["cpu_cliente_nucleos_max"] = round(float(max(mon.cpu_cliente)), 2) if mon.cpu_cliente else None
            salida["escalones"][str(tasa)] = r
            print(f"workers={workers} tasa={tasa}: p50={r['latencia_ms'].get('p50')} p95={r['latencia_ms'].get('p95')} "
                  f"rps={r['rendimiento_rps']} errores={r['tasa_errores_pct']}% {r['estados_error']} "
                  f"cpu={r['cpu_nucleos_p50']} cliente={r['cpu_cliente_nucleos_p50']}", flush=True)
            esperar_desagote()
    finally:
        bajar(proc)
    return salida


def prueba_robustez(cuerpos):
    """Entradas inválidas mezcladas con válidas a 20 peticiones por segundo, y casos límite de largo, uno a la vez."""
    rng = np.random.default_rng(SEMILLA)
    mezcla, tipos = [], []
    for i in range(400):
        u = rng.random()
        if u < 0.10:
            mezcla.append({"id_epicrisis": f"corta-{i}", "texto": "Paciente estable.", "codigos_cie": []})
            tipos.append("texto_corto")
        elif u < 0.15:
            mezcla.append('{"id_epicrisis": "x", "texto": ')               # JSON cortado
            tipos.append("json_invalido")
        else:
            mezcla.append(cuerpos[i % len(cuerpos)])
            tipos.append("valida")
    proc = levantar(1)
    salida = {}
    try:
        asyncio.run(escalon(cuerpos, 10, CALENTAMIENTO_S))        # calentamiento, no se cuenta
        esperar_desagote()
        t0, res = asyncio.run(escalon(mezcla, 20, DURACION, tipos))
        por_tipo = {}
        for tipo, esperado in (("valida", 200), ("texto_corto", 422), ("json_invalido", 422)):
            sub = [r for r in res if r["tipo"] == tipo]
            por_tipo[tipo] = {"esperado": esperado, **resumir(t0, sub, esperado)}
        salida["mezcla_20rps"] = por_tipo
        esperar_desagote()
        base = " ".join(c["texto"] for c in cuerpos[:40])
        limite = {}
        for etiqueta, largo in (("100_000", 100_000), ("1_000_000", 1_000_000)):
            texto = (base * (largo // len(base) + 1))[:largo]
            tiempos, estados = [], []
            for k in range(3):
                cuerpo = {"id_epicrisis": f"limite-{etiqueta}-{k}", "texto": texto, "codigos_cie": []}
                t0, res = asyncio.run(escalon([cuerpo], 1, 1))
                tiempos.append((res[0]["fin"] - res[0]["inicio"]) * 1000)
                estados.append(res[0]["estado"])
            limite[etiqueta] = {"caracteres": largo, "ms": [round(t, 1) for t in tiempos], "estados": estados}
            print("caso límite", etiqueta, limite[etiqueta], flush=True)
        salida["casos_limite"] = limite
    finally:
        bajar(proc)
    return salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--robustez", action="store_true")
    ap.add_argument("--escalones", type=int, nargs="+", default=ESCALONES)
    ap.add_argument("--salida", default="carga.json")
    args = ap.parse_args()
    ESCALONES[:] = args.escalones
    if sys.platform == "win32":          # el temporizador de Windows va de 15.6 en 15.6 ms; se pide 1 ms al cliente
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    preparar_entorno()
    modelos = asegurar_modelos()
    cuerpos = cuerpos_largos(300, SEMILLA + 200)
    salida = {"entorno": entorno(), "modelos": modelos, "duracion_s": DURACION, "tiempo_limite_s": TIEMPO_LIMITE,
              "largo_caracteres": largos([(c["id_epicrisis"], c["texto"]) for c in cuerpos]), "pruebas": []}
    for w in args.workers:
        salida["pruebas"].append(prueba_escalones(w, cuerpos))
        guardar(args.salida, salida)
    if args.robustez:
        salida["robustez"] = prueba_robustez(cuerpos)
        print(json.dumps(salida["robustez"]["mezcla_20rps"], indent=1)[:2500])
    print("Guardado en", guardar(args.salida, salida))


if __name__ == "__main__":
    main()
