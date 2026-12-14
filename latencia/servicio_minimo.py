# -*- coding: utf-8 -*-
"""
Servicio HTTP mínimo para la prueba de carga. Envuelve la misma secuencia de la pantalla “Detectar” (variables del
texto, contrato y detector.detectar) sin guardar en la base. No es parte del prototipo ni se despliega: la aplicación
publicada es Streamlit, que no expone una API. El modelo se abre una sola vez, al arrancar el proceso (precarga).

Uso (lo lanza latencia.carga):  python -m uvicorn latencia.servicio_minimo:app --port 8765 --workers 1
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .comun import preparar_entorno

preparar_entorno()
from prototipo import contrato, detector, extraccion  # noqa: E402

DET = detector.cargar()
CATS = DET.categorias()
app = FastAPI()


class Entrada(BaseModel):
    id_epicrisis: str
    texto: str
    codigos_cie: list[str] = []
    version_cie: int = 10


@app.get("/salud")
def salud():
    return {"ok": True, "modelo": DET.sha256[:12]}


@app.post("/detectar")
def detectar(e: Entrada):
    ep = contrato.Epicrisis(e.id_epicrisis, e.texto, {}, list(e.codigos_cie), e.version_cie)
    ep, _ = extraccion.completar(ep, CATS)
    dets, errores = detector.detectar(DET, [ep])
    if errores:
        raise HTTPException(status_code=422, detail=sum(errores.values(), []))
    return dets[0].como_dict()
