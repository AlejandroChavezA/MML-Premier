"""InferenceService: predicción sin entrenamiento, reusando el código existente.

Premier  -> mismo camino que `run.py jornada` (PredictionMenu + src/menu_actions.py).
Otras    -> mismo camino que `run.py jornada --league X` (core.predict_week).

No hay lógica predictiva propia acá: solo orquestación (resolver jornada,
juntar salida, enviar). Si cambia la lógica en src/ o core/, producción la
hereda -- y tests/golden.py detecta si eso cambió alguna predicción.
"""
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from inference.artifacts import PROJECT_ROOT

for _p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402

import menu_actions  # noqa: E402
from season_utils import get_current_phase, get_current_season  # noqa: E402

PREMIER = "premier_league"


class TrainingForbidden(RuntimeError):
    pass


def _forbid_training() -> None:
    """Hace imposible entrenar dentro de este proceso (defensa en profundidad:
    además de PredictionMenu.initialize(allow_training=False))."""
    from prediction_models import MatchPredictor
    from goals_predictor import GoalsPredictor
    from core.models.outcome_xgb import OutcomeXGB
    from core.models.goals_glm import GoalsGLM
    from core.models.dixon_coles import DixonColesModel

    def _blocked(*_a, **_k):
        raise TrainingForbidden("Entrenamiento deshabilitado en producción (inference/)")

    for cls, name in ((MatchPredictor, "train_models"), (GoalsPredictor, "train"),
                      (OutcomeXGB, "train"), (GoalsGLM, "train"), (DixonColesModel, "fit")):
        setattr(cls, name, _blocked)


def _resolve_matchday(status: Dict, matchday: Optional[int], mode: str) -> int:
    """Misma resolución que run.py (--matchday / --next / --last-finished)."""
    if matchday is not None:
        if matchday not in status['available_matchdays']:
            raise ValueError(f"Jornada {matchday} no válida")
        return matchday
    if mode == "last_finished":
        md = menu_actions.resolve_last_finished_matchday(status)
        if md is None:
            raise ValueError("No hay jornadas completadas")
        return md
    md = menu_actions.resolve_next_matchday(status)
    if md is None:
        raise ValueError("No hay jornadas pendientes")
    return md


def data_freshness_warnings(matches: pd.DataFrame, now: Optional[datetime] = None) -> List[str]:
    """Partidos con fecha pasada (>1 día) que siguen sin FINISHED: los datos
    probablemente no se actualizaron (correr scripts/update_data.py)."""
    now = now or datetime.now()
    df = matches.copy()
    dates = pd.to_datetime(df['date'], errors='coerce', utc=True).dt.tz_localize(None)
    status = df['status'].astype(str).str.upper()
    stale = df[(dates < now - timedelta(days=1))
               & ~status.isin(['FINISHED', 'POSTPONED', 'CANCELLED', 'CANCELED', 'SUSPENDED', 'AWARDED'])]
    if stale.empty:
        return []
    return [f"{len(stale)} partido(s) con fecha pasada sin resultado (el más viejo: "
            f"{dates[stale.index].min():%Y-%m-%d}); datos posiblemente desactualizados"]


class InferenceService:
    def __init__(self, allow_training: bool = False):
        self.allow_training = allow_training
        if not allow_training:
            _forbid_training()
        self._menu = None

    # ------------------------------------------------------------------ Premier
    def premier_menu(self):
        """PredictionMenu inicializado una sola vez (carga modelos + datos)."""
        if self._menu is None:
            from menu_interface import PredictionMenu
            menu = PredictionMenu()
            if not menu.initialize(allow_training=self.allow_training):
                raise RuntimeError("No se pudo inicializar el predictor Premier (ver logs)")
            self._menu = menu
        return self._menu

    def predict_premier(self, season: Optional[int] = None, matchday: Optional[int] = None,
                        mode: str = "next", model: Optional[str] = None) -> Dict:
        menu = self.premier_menu()
        season = season if season is not None else get_current_season()
        status = menu_actions.get_jornada_status(menu.project_root, season)
        md = _resolve_matchday(status, matchday, mode)

        if model is not None:
            if model not in menu.predictor.models:
                raise ValueError(f"Modelo no válido: {model}. Disponibles: {sorted(menu.predictor.models)}")
            menu.current_model = model
        model_used = menu.current_model

        raw = menu_actions.predict_jornada(menu.predictor, md, season, model_used)
        if raw and 'error' in raw[0]:
            raise RuntimeError(raw[0]['error'])
        raw = [p for p in raw if 'error' not in p]

        menu.current_matchday = md
        over_under = [menu._get_over_under_prediction(p) for p in raw]
        panel = menu.transform_to_panel_format(raw)

        # Estado real del partido (TIMED/FINISHED/...) desde el CSV; la predicción
        # legacy no lo trae y no se le agrega para no alterar lo que consumen
        # send_to_dashboard()/historial.
        m = status['matches']
        status_by_match = {(r.home_team, r.away_team): str(r.status)
                           for r in m[m['matchday'] == md].itertuples()}
        statuses = [status_by_match.get((p['home_team'], p['away_team'])) for p in raw]

        return {
            "league": PREMIER, "season": season, "phase": None, "matchday": md,
            "model": model_used, "raw": raw, "over_under": over_under, "panel": panel,
            "statuses": statuses,
            "data_warnings": data_freshness_warnings(status['matches']),
        }

    # -------------------------------------------------------------- Multi-liga
    def predict_multileague(self, league: str, season: Optional[int] = None,
                            matchday: Optional[int] = None, phase: Optional[str] = None,
                            mode: str = "next") -> Dict:
        from core.league_config import load_league_config
        from core.panel_export import ensemble_predictions_to_panel_format
        from core.predict_week import predict_week
        from menu_interface import TEAM_METADATA

        cfg = load_league_config(league)
        season = season if season is not None else get_current_season(league_cfg=cfg)
        phase = phase if phase else get_current_phase(cfg)
        if cfg.season_type == "split" and phase is None:
            raise ValueError(f"'{league}' requiere phase AP|CL")

        status = menu_actions.get_jornada_status(PROJECT_ROOT, season, data_dir=cfg.data_dir_path, phase=phase)
        md = _resolve_matchday(status, matchday, mode)

        raw = predict_week(league, md, season, phase)
        team_codes, team_logos = TEAM_METADATA.get(cfg.slug, ({}, {}))
        panel = ensemble_predictions_to_panel_format(raw, cfg, team_codes, team_logos)

        return {
            "league": cfg.slug, "season": season, "phase": phase, "matchday": md,
            "model": "ensemble", "raw": raw, "over_under": [p.get("over_under") for p in raw],
            "panel": panel, "data_warnings": data_freshness_warnings(status['matches']),
        }

    def predict(self, league: str, **kwargs) -> Dict:
        if league == PREMIER:
            kwargs.pop("phase", None)
            return self.predict_premier(**kwargs)
        kwargs.pop("model", None)
        return self.predict_multileague(league, **kwargs)

    # ------------------------------------------------------- Efectos laterales
    def record_history(self, run: Dict) -> None:
        """Igual que run.py: las ligas multi-liga guardan historial (solo partidos
        no jugados) en cada corrida; Premier solo al enviar al panel."""
        if run["league"] != PREMIER:
            from core.history import append_predictions
            append_predictions(run["league"], run["matchday"], run["season"], run["raw"])

    def send(self, run: Dict) -> bool:
        """Envía al panel por el mismo camino que run.py --send. Devuelve éxito."""
        if run["league"] == PREMIER:
            menu = self.premier_menu()
            menu.current_matchday = run["matchday"]
            # send_to_dashboard también guarda el historial Premier si el POST fue OK
            return bool(menu.send_to_dashboard(run["raw"], run["matchday"]))

        from menu_interface import PredictionMenu
        menu = PredictionMenu()  # sin initialize(): solo se usa para credenciales + POST
        if not run["panel"]:
            return False
        api_key = menu.get_api_key()
        if not api_key:
            raise RuntimeError("No hay credenciales del panel (ver .env.example)")
        ok, _data = menu._post_predictions_to_import(run["panel"], api_key)
        return bool(ok)
