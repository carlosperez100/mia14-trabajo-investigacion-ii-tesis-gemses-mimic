# -*- coding: utf-8 -*-
"""
Compara dos copias de los modelos de demostración (por ejemplo, las de latencia/_modelos/ y las copiadas del servidor): huellas,
vocabularios, IDF, número de atributos y mayor diferencia entre coeficientes y términos independientes.

Uso, desde la raíz del repositorio:  python -m latencia.servidor.comparar_modelos <carpeta_a> <carpeta_b>
"""
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prototipo import modelo_demo  # noqa: E402,F401  (deja importable el módulo de atributos que el modelo necesita)


def _huella(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def _vectorizadores(pipe_principal):
    for nombre, tr, _ in pipe_principal.named_steps["atributos"].transformers_:
        if hasattr(tr, "vocabulary_"):
            yield nombre, tr


def main(a, b):
    a, b = Path(a), Path(b)
    for f in ("modelo_demo.joblib", "modelo_demo_anexo02.joblib"):
        print(f, "huellas", _huella(a / f), _huella(b / f))
    ma, mb = joblib.load(a / "modelo_demo.joblib"), joblib.load(b / "modelo_demo.joblib")
    va, vb = dict(_vectorizadores(ma)), dict(_vectorizadores(mb))
    for nombre in va:
        print(f"principal {nombre}: {len(va[nombre].vocabulary_)} términos, vocabulario igual "
              f"{va[nombre].vocabulary_ == vb[nombre].vocabulary_}, IDF igual {np.array_equal(va[nombre].idf_, vb[nombre].idf_)}")
    ca, cb = ma.named_steps["clf"], mb.named_steps["clf"]
    print("principal: atributos", ca.coef_.shape[1], cb.coef_.shape[1],
          "| dif. máx. coeficientes", float(np.abs(ca.coef_ - cb.coef_).max()),
          "| dif. máx. término independiente", float(np.abs(ca.intercept_ - cb.intercept_).max()))
    ea, eb = joblib.load(a / "modelo_demo_anexo02.joblib"), joblib.load(b / "modelo_demo_anexo02.joblib")
    ta, tb = ea["pipe"].named_steps["texto"], eb["pipe"].named_steps["texto"]
    iguales = all(x[1].vocabulary_ == y[1].vocabulary_ and np.array_equal(x[1].idf_, y[1].idf_)
                  for x, y in zip(ta.transformer_list, tb.transformer_list))
    dif = max(max(float(np.abs(x.coef_ - y.coef_).max()), float(np.abs(x.intercept_ - y.intercept_).max()))
              for x, y in zip(ea["pipe"].named_steps["eventos"].estimators_, eb["pipe"].named_steps["eventos"].estimators_))
    print("Id. de Evento: vocabularios e IDF iguales", iguales, "| clases iguales", list(ea["clases"]) == list(eb["clases"]),
          "| dif. máx. coeficientes y términos independientes", dif)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
