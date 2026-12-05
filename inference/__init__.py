"""Capa de producción / inferencia de MML-Premier.

Fachada delgada sobre el código existente: NO reimplementa features ni modelos.
Llama a las mismas funciones que `run.py` y el menú interactivo
(src/menu_actions.py, src/menu_interface.PredictionMenu, core/predict_week.py),
pero sin entrenar nunca y validando antes los artefactos publicados
(models/MANIFEST.json).

- artifacts.py : qué archivos necesita producción + validación del manifiesto
- service.py   : InferenceService (predicción Premier legacy y multi-liga core/)
- output.py    : escritura de resultados JSON/CSV en outputs/
- runlog.py    : logging a logs/ y registro de ejecuciones (runs.jsonl)

Entrada para el orquestador: scripts/predict.py (ver deploy/README_DEPLOY.md).
"""
