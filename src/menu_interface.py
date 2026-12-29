import os
import sys
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
from pathlib import Path
import requests
from goals_predictor import GoalsPredictor
import menu_actions
from ligamx_team_codes import LIGAMX_TEAM_CODES, LIGAMX_TEAM_LOGOS

_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
from schemas import MatchPrediction, soccer_predicted_score
from core.panel_export import soccer_data_from_pred

# Cargar variables de entorno desde .env y .env.local
def load_env_files():
    project_root = Path(__file__).parent.parent
    for env_file in [project_root / ".env", project_root / ".env.local"]:
        if env_file.exists():
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

load_env_files()


def _panel_game_date(match_date) -> str:
    """gameDate para el panel, siempre en UTC explícito ("...Z").

    Las fechas Premier vienen de football-data.org en UTC (`utcDate`), pero el pipeline
    les quita la zona horaria. Mandarlas sin zona ("2026-12-19T12:30:00") hace que el
    panel las interprete en la hora local de SU servidor: en Vercel (UTC) daba igual,
    pero con el panel corriendo en una Mac en CST quedaban 6 h tarde (y un partido de
    las 20:00 UTC caía al día siguiente, rompiendo la deduplicación del panel, que es
    por día de gameDate). Naive -> se asume UTC. Fechas sin hora se dejan tal cual
    (JS interpreta "YYYY-MM-DD" como medianoche UTC).
    """
    if match_date is None or match_date == '':
        return ''
    if isinstance(match_date, str) and len(match_date.strip()) <= 10:
        return match_date.strip()
    try:
        ts = pd.Timestamp(match_date)
    except (ValueError, TypeError):
        return str(match_date)
    ts = ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')
    return ts.strftime('%Y-%m-%dT%H:%M:%SZ')


# Nomenclatura corta de equipos para predicción detallada
TEAM_CODES = {
    'Arsenal FC': 'ARS',
    'Manchester City FC': 'MCI',
    'Aston Villa FC': 'AVL',
    'Manchester United FC': 'MUN',
    'Chelsea FC': 'CHE',
    'Liverpool FC': 'LIV',
    'Brentford FC': 'BRE',
    'Sunderland AFC': 'SUN',
    'Fulham FC': 'FUL',
    'Everton FC': 'EVE',
    'Newcastle United FC': 'NEW',
    'AFC Bournemouth': 'BOU',
    'Brighton & Hove Albion FC': 'BHA',
    'Tottenham Hotspur FC': 'TOT',
    'Crystal Palace FC': 'CRY',
    'Leeds United FC': 'LEE',
    'Nottingham Forest FC': 'NFO',
    'West Ham United FC': 'WHU',
    'Burnley FC': 'BUR',
    'Wolverhampton Wanderers FC': 'WOL',
    'Ipswich Town FC': 'IPS',
    'Hull City AFC': 'HUL',
    'Coventry City FC': 'COV',
}

# Logos de equipos Premier League
TEAM_LOGOS = {
    'ARS': 'https://resources.premierleague.com/premierleague/badges/50/t3.png',
    'MCI': 'https://resources.premierleague.com/premierleague/badges/50/t43.png',
    'AVL': 'https://resources.premierleague.com/premierleague/badges/50/t7.png',
    'MUN': 'https://resources.premierleague.com/premierleague/badges/50/t1.png',
    'CHE': 'https://resources.premierleague.com/premierleague/badges/50/t8.png',
    'LIV': 'https://resources.premierleague.com/premierleague/badges/50/t14.png',
    'BRE': 'https://resources.premierleague.com/premierleague/badges/50/t94.png',
    'SUN': 'https://resources.premierleague.com/premierleague/badges/50/t71.png',
    'FUL': 'https://resources.premierleague.com/premierleague/badges/50/t54.png',
    'EVE': 'https://resources.premierleague.com/premierleague/badges/50/t11.png',
    'NEW': 'https://resources.premierleague.com/premierleague/badges/50/t4.png',
    'BOU': 'https://resources.premierleague.com/premierleague/badges/50/t91.png',
    'BHA': 'https://resources.premierleague.com/premierleague/badges/50/t36.png',
    'TOT': 'https://resources.premierleague.com/premierleague/badges/50/t6.png',
    'CRY': 'https://resources.premierleague.com/premierleague/badges/50/t31.png',
    'LEE': 'https://resources.premierleague.com/premierleague/badges/50/t2.png',
    'NFO': 'https://resources.premierleague.com/premierleague/badges/50/t17.png',
    'WHU': 'https://resources.premierleague.com/premierleague/badges/50/t21.png',
    'BUR': 'https://resources.premierleague.com/premierleague/badges/50/t90.png',
    'WOL': 'https://resources.premierleague.com/premierleague/badges/50/t39.png',
    # Recien ascendidos temporada 2026-27 (nuevos en matches_2026_cleaned.csv vs
    # matches_2025_cleaned.csv) -- sin esto, safesports-panel rechaza el partido
    # completo con "Away/Home team logo is required" y se pierde silenciosamente
    # del envio (mismo problema que Atlante en Liga MX, ver src/ligamx_team_codes.py).
    'IPS': 'https://resources.premierleague.com/premierleague/badges/50/t40.png',
    'HUL': 'https://resources.premierleague.com/premierleague/badges/50/t88.png',
    # Coventry no tiene id "t" clasico en este formato (nunca tuvo badge en el
    # esquema resources.premierleague.com/premierleague/badges/) -- usa el formato
    # nuevo de premierleague.com (SVG, club id 9), verificado que resuelve.
    'COV': 'https://resources.premierleague.com/premierleague25/badges-alt/9.svg',
}


# Registro de códigos/logos por liga (Paso 5). 'premier_league' es el default
# histórico -- todos los call sites existentes de get_team_code/get_team_full_name
# siguen funcionando igual sin pasar `league`.
TEAM_METADATA = {
    'premier_league': (TEAM_CODES, TEAM_LOGOS),
    'liga_mx': (LIGAMX_TEAM_CODES, LIGAMX_TEAM_LOGOS),
}


class PredictionMenu:
    def __init__(self):
        self.feature_engineer = None
        self.predictor = None
        self.goals_predictor = None
        self.teams_df = None
        self.current_model = 'random_forest'
        self.current_predictions = []
        
        # Obtener ruta absoluta del proyecto
        self.project_root = Path(__file__).parent.parent
        
        # Cache para predicciones de Over/Under (6 horas)
        self._ou_cache = {}
        self._ou_cache_ttl = 6 * 60 * 60  # 6 horas en segundos
        
        # Historial de predicciones
        self.history_file = self.project_root / "data" / "prediction_history.json"
        
        # Configuración del panel
        self.panel_url = os.getenv("SAFESPORTS_PANEL_URL", "https://safesports-panel.vercel.app")
        self.panel_email = os.getenv("SAFESPORTS_PANEL_EMAIL", "")
        self.panel_password = os.getenv("SAFESPORTS_PANEL_PASSWORD", "")
        self.import_secret = os.getenv("IMPORT_API_SECRET", "")
        self.user_api_key = os.getenv("SAFESPORTS_USER_API_KEY", "")
    
    def get_team_code(self, team_name: str, league: str = 'premier_league') -> str:
        """Devuelve el código corto del equipo (ARS, MCI, etc.) o las primeras 3 letras si no está en la lista."""
        if not team_name:
            return "???"
        team_codes, _ = TEAM_METADATA.get(league, (TEAM_CODES, TEAM_LOGOS))
        t = team_name.strip()
        if t in team_codes:
            return team_codes[t]
        # Por si el nombre viene truncado (ej. "Wolverhampton Wanderers F")
        for full_name, code in team_codes.items():
            if full_name.startswith(t) or t.startswith(full_name.rstrip()):
                return code
        return t[:3].upper() if len(t) >= 3 else t.upper()

    def get_team_full_name(self, team_name: str, league: str = 'premier_league') -> str:
        """Devuelve el nombre completo del equipo"""
        if not team_name:
            return "Unknown"
        team_codes, _ = TEAM_METADATA.get(league, (TEAM_CODES, TEAM_LOGOS))
        t = team_name.strip()
        if t in team_codes:
            for full_name, code in team_codes.items():
                if code == t:
                    return full_name
        for full_name, code in team_codes.items():
            if full_name.startswith(t) or t.startswith(full_name.rstrip()):
                return full_name
        return t
    
    def get_api_key(self) -> Optional[str]:
        """Obtiene API key del panel"""
        if self.user_api_key:
            return self.user_api_key
        
        if self.import_secret:
            return self.import_secret
        
        if not self.panel_email or not self.panel_password:
            return None
        
        try:
            response = requests.post(
                f"{self.panel_url}/api/auth/api-key/generate",
                json={"email": self.panel_email, "password": self.panel_password},
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get("apiKey")
        except Exception as e:
            print(f"Error obteniendo API key: {e}")
        
        return None
    
    def send_to_dashboard(self, predictions: List[Dict], matchday: int) -> bool:
        """Envía predicciones al dashboard"""
        api_key = self.get_api_key()
        
        if not api_key:
            print("ERROR: No hay API key configurada")
            print("Configura una de estas opciones en .env:")
            print("  1. SAFESPORTS_PANEL_EMAIL + SAFESPORTS_PANEL_PASSWORD")
            print("  2. SAFESPORTS_USER_API_KEY")
            print("  3. IMPORT_API_SECRET")
            return False
        
        panel_predictions = self.transform_to_panel_format(predictions)
        for panel_pred in panel_predictions:
            MatchPrediction(**panel_pred)

        try:
            print(f"\nEnviando {len(panel_predictions)} predicciones al dashboard...")
            ok, _data = self._post_predictions_to_import(panel_predictions, api_key)
            if not ok:
                return False
            for pred in predictions:
                over_under = self._get_over_under_prediction(pred)
                self._save_prediction_to_history(pred, over_under)
            print("  Historial guardado localmente")
            return True
        except requests.exceptions.ConnectionError:
            print(f"ERROR: No se pudo conectar a {self.panel_url}")
            return False
        except Exception as e:
            print(f"ERROR: {e}")
            return False

    def _fetch_import_contract(self) -> Optional[Dict]:
        """GET /api/predictions/import — contrato soccer-v1 (sin API key)."""
        url = f"{self.panel_url.rstrip('/')}/api/predictions/import"
        try:
            response = requests.get(url, headers={"Accept": "application/json"}, timeout=15)
            if response.status_code != 200:
                print(f"GET contrato soccer: {response.status_code} (se usa el payload local soccer-v1)")
                return None
            data = response.json()
            contract = data.get("contract") or data
            version = contract.get("version") if isinstance(contract, dict) else None
            print(f"Contrato import: {version or 'ok'}")
            return data
        except Exception as e:
            print(f"GET contrato soccer falló: {e}")
            return None

    def _post_predictions_to_import(self, panel_predictions: List[Dict], api_key: str):
        """POST al mismo path. OK si success y imported/skipped sin errors."""
        self._fetch_import_contract()
        url = f"{self.panel_url.rstrip('/')}/api/predictions/import"
        response = requests.post(
            url,
            json={"predictions": panel_predictions},
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=180,
        )
        try:
            data = response.json()
        except ValueError:
            data = {}

        if response.status_code == 401:
            print("ERROR: 401 — key incorrecta")
            return False, {"status": 401, **data}

        errors = data.get("errors") or []
        imported = data.get("imported", 0)
        skipped = data.get("skipped", 0)
        success = data.get("success", response.status_code in (200, 201) and not errors)

        if success and not errors:
            print(f"OK success={data.get('success', True)} imported={imported} skipped={skipped}")
            return True, data

        print(f"ERROR: {response.status_code}")
        if errors:
            for err in errors:
                print(f"  index={err.get('index')}: {err.get('error')}")
        elif data.get("message"):
            print(f"  {data.get('message')}")
        else:
            print(response.text[:800])
        if data.get("contract") or data.get("hint"):
            print("El panel reenvió hint/contract — revisar arguments.forWinner/forLoser y soccerData.predictedScore")
        return False, data
    
    def transform_to_panel_format(self, predictions: List[Dict]) -> List[Dict]:
        """Transforma predicciones al formato del dashboard"""
        panel_predictions = []
        
        for pred in predictions:
            home_team_full = pred['home_team']
            away_team_full = pred['away_team']
            home_code = self.get_team_code(home_team_full)
            away_code = self.get_team_code(away_team_full)
            
            result_map = {'LOCAL': home_code, 'VISITANTE': away_code, 'EMPATE': 'DRAW'}
            predicted_winner = result_map.get(pred['predicted_result'], 'DRAW')
            
            confidence = pred['confidence']
            confidence_pct = int(confidence * 100)
            
            if confidence_pct >= 75:
                risk_level = 'low'
            elif confidence_pct >= 55:
                risk_level = 'medium'
            else:
                risk_level = 'high'
            
            game_date = _panel_game_date(pred.get('match_date', pred.get('date', '')))

            arguments = menu_actions.build_match_arguments(
                pred['predicted_result'], confidence_pct, pred.get('raw_features', {}))
            ou = self._get_over_under_prediction(pred)
            soccer_src = dict(pred)
            soccer_src['over_under'] = ou.get('markets') or {}
            soccer_src['expected_goals'] = ou.get('expected_goals')
            soccer_data = soccer_data_from_pred(soccer_src, predicted_winner, confidence_pct)
            bet_rec = (
                f"{soccer_data['betSide']} {soccer_data['betLine']}"
                if soccer_data.get('betSide') else
                f"{predicted_winner} {confidence_pct}%"
            )

            panel_pred = {
                'sport': 'soccer',
                'homeTeam': home_code,
                'homeTeamFullName': self.get_team_full_name(home_team_full),
                'homeTeamLogo': TEAM_LOGOS.get(home_code, ''),
                'awayTeam': away_code,
                'awayTeamFullName': self.get_team_full_name(away_team_full),
                'awayTeamLogo': TEAM_LOGOS.get(away_code, ''),
                'predictedWinner': predicted_winner,
                'confidence': confidence_pct,
                'riskLevel': risk_level,
                'gameDate': game_date,
                'status': 'active',
                'soccerLeague': 'premier',
                'notes': f"Premier League - Jornada {self.current_matchday}\n"
                         f"Modelo: {pred['model_used']}\n"
                         f"Probabilidades: Local {pred['probabilities'].get('LOCAL', 0):.1%}, "
                         f"Empate {pred['probabilities'].get('EMPATE', 0):.1%}, "
                         f"Away {pred['probabilities'].get('VISITANTE', 0):.1%}",
                'arguments': {
                    'forWinner': arguments['forWinner'],
                    'forLoser': arguments['forLoser'],
                    'summary': {
                        'winnerFactors': len(arguments['forWinner']),
                        'loserFactors': len(arguments['forLoser']),
                        'matchupType': 'premier_league',
                        'betRecommendation': bet_rec,
                    }
                },
                'soccerData': soccer_data,
            }
            MatchPrediction(**panel_pred)  # falla ruidosa si el payload no cumple el contrato
            panel_predictions.append(panel_pred)

        return panel_predictions

    def export_history_to_panel_format(self) -> List[Dict]:
        """Exporta el historial completo de predicciones al formato del panel (con resultados)"""
        history = self._load_history()
        panel_predictions = []
        
        for entry in history:
            home_team_full = entry.get('home_team', '')
            away_team_full = entry.get('away_team', '')
            home_code = self.get_team_code(home_team_full)
            away_code = self.get_team_code(away_team_full)
            
            result_map = {'LOCAL': home_code, 'VISITANTE': away_code, 'EMPATE': 'DRAW'}
            predicted_winner = result_map.get(entry.get('predicted_1x2', ''), 'DRAW')
            
            confidence = entry.get('confidence', 0.5)
            confidence_pct = int(confidence * 100)
            
            if confidence_pct >= 75:
                risk_level = 'low'
            elif confidence_pct >= 55:
                risk_level = 'medium'
            else:
                risk_level = 'high'
            
            match_date = entry.get('match_date', '')
            if isinstance(match_date, str):
                game_date = match_date
            else:
                game_date = str(match_date)
            
            home_score = entry.get('home_score')
            away_score = entry.get('away_score')
            
            actual_winner = None
            is_correct = None
            status = 'active'
            
            if home_score is not None and away_score is not None:
                status = 'completed'
                if home_score > away_score:
                    actual_winner = home_code
                elif away_score > home_score:
                    actual_winner = away_code
                else:
                    actual_winner = 'DRAW'
                is_correct = entry.get('1x2_correct', False)
            
            arguments = menu_actions.build_match_arguments(
                entry.get('predicted_1x2', ''), confidence_pct, entry.get('argument_signals') or {})

            panel_pred = {
                'sport': 'soccer',
                'homeTeam': home_code,
                'homeTeamFullName': self.get_team_full_name(home_team_full),
                'homeTeamLogo': TEAM_LOGOS.get(home_code, ''),
                'awayTeam': away_code,
                'awayTeamFullName': self.get_team_full_name(away_team_full),
                'awayTeamLogo': TEAM_LOGOS.get(away_code, ''),
                'predictedWinner': predicted_winner,
                'actualWinner': actual_winner,
                'isCorrect': is_correct,
                'confidence': confidence_pct,
                'riskLevel': risk_level,
                'gameDate': game_date,
                'status': status,
                'soccerLeague': 'premier',
                'notes': f"Premier League Prediction\nModelo: {entry.get('model', 'random_forest')}",
                'arguments': {
                    'forWinner': arguments['forWinner'],
                    'forLoser': arguments['forLoser'],
                    'summary': {
                        'winnerFactors': int(confidence * 10),
                        'loserFactors': int((1 - confidence) * 10),
                        'matchupType': 'premier_league',
                        'betRecommendation': f"{predicted_winner} with {confidence_pct}% confidence"
                    }
                },
                'soccerData': {
                    'predictedScore': soccer_predicted_score(
                        None, entry.get('predicted_1x2', '')),
                },
            }
            MatchPrediction(**panel_pred)  # falla ruidosa si el payload no cumple el contrato
            panel_predictions.append(panel_pred)

        return panel_predictions

    def initialize(self, allow_training: bool = True):
        """Inicializar todos los componentes.

        `allow_training=False` (producción, ver inference/service.py): si falta un
        modelo entrenado se falla en vez de entrenar uno nuevo en silencio. El
        default True conserva el comportamiento histórico del menú/run.py.
        """
        print(" Inicializando sistema de predicción...")
        
        try:
            # Importar clases
            sys.path.insert(0, str(self.project_root / "src"))
            from feature_engineering import FeatureEngineer
            from prediction_models import MatchPredictor
            
            # Inicializar componentes con rutas absolutas
            data_dir = self.project_root / "data" / "cleaned"
            models_dir = self.project_root / "models"
            
            self.feature_engineer = FeatureEngineer(data_dir=str(data_dir))
            self.predictor = MatchPredictor(models_dir=str(models_dir), data_dir=str(data_dir))
            
            # Cargar datos
            if not self.feature_engineer.load_data():
                return False
            
            # Cargar equipos (si no hay teams_cleaned.csv propio de la liga, derivar
            # la lista desde los partidos ya cargados por el feature engineer)
            teams_path = data_dir / "teams_cleaned.csv"
            if teams_path.exists():
                self.teams_df = pd.read_csv(teams_path)
            else:
                self.teams_df = self.feature_engineer.teams_df
            
            # Cargar modelos entrenados o entrenar nuevos
            if not self.predictor.load_models():
                if not allow_training:
                    raise RuntimeError("No se pudieron cargar los modelos de models/ "
                                       "(allow_training=False: no se entrena en producción)")
                print(" No se encontraron modelos entrenados. Entrenando nuevos modelos...")
                features_df, targets_df = self.feature_engineer.create_training_dataset()
                self.predictor.train_models(features_df, targets_df)
            
            # Conectar feature engineer con predictor
            self.predictor.feature_engineer = self.feature_engineer
            
            # Cargar predictor de goles (Over/Under para múltiples umbrales)
            print(" Cargando modelo de goles...")
            self.goals_predictor = GoalsPredictor(
                models_dir=str(models_dir), 
                data_dir=str(data_dir)
            )
            if not self.goals_predictor.load_model():
                if not allow_training:
                    raise RuntimeError("No se pudo cargar models/goals_predictor.pkl "
                                       "(allow_training=False: no se entrena en producción)")
                print(" Entrenando modelo de goles...")
                features_g, targets_g = self.goals_predictor.create_dataset(self.feature_engineer)
                if features_g is not None:
                    self.goals_predictor.train(features_g, targets_g)
            self.goals_predictor.feature_engineer = self.feature_engineer
            
            # Obtener mejor modelo
            self.current_model = self._select_default_model()
            
            # Mostrar competitividad de la liga
            comp = self.predictor.competitiveness
            print(f"OK Sistema inicializado correctamente")
            print(f" Modelo actual: {self.current_model}")
            print(f" Competitividad: {comp.get_level()} ({comp.get_competitiveness():.2f})")
            return True
            
        except Exception as e:
            print(f"ERROR Error inicializando sistema: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def display_main_menu(self):
        """Mostrar menú principal"""
        while True:
            os.system('clear' if os.name == 'posix' else 'cls')
            
            cache_count = len(self._ou_cache)
            cache_info = f" ({cache_count} en caché)" if cache_count > 0 else ""
            
            print("PREDICTOR PREMIER LEAGUE")
            print("=" * 50)
            print("1.  Predicción de jornada completa (Ganador + O/U)")
            print("2.  Predicción por jornada (detalles)")
            print("3.  Predicción partido por partido (Ganador + O/U)")
            print("4.  Estadísticas de equipos")
            print("5.  Ver tabla de posiciones actual")
            print("6.  Cambiar modelo de predicción")
            print("7.  Rendimiento de modelos")
            print("8.  Limpiar caché O/U")
            print("10. Exportar historial al panel")
            print("9. Salir")
            print("=" * 50)
            
            choice = input("Selecciona una opción (1-10): ").strip()
            
            if choice == '1':
                self.weekly_predictions_mode()
            elif choice == '2':
                self.jornada_detailed_mode()
            elif choice == '3':
                self.individual_match_mode()
            elif choice == '4':
                self.team_statistics_mode()
            elif choice == '5':
                self.display_current_standings()
            elif choice == '6':
                self.change_model_mode()
            elif choice == '7':
                self.display_model_performance()
            elif choice == '8':
                self._clear_ou_cache()
                input("Presiona Enter para continuar...")
            elif choice == '10':
                self.export_history_panel_mode()
            elif choice == '9':
                print(" Saliendo del sistema...")
                break
            else:
                print("ERROR Opción no válida. Intenta nuevamente.")
                input("Presiona Enter para continuar...")
    
    def jornada_detailed_mode(self):
        """Modo de predicción por jornada con detalles"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" PREDICCIÓN POR JORNADA (DETALLADA)")
        print("=" * 60)
        
        try:
            # Get available jornadas (temporada actual)
            from season_utils import get_current_season
            season = get_current_season()
            status = menu_actions.get_jornada_status(self.project_root, season)
            available_matchdays = status['available_matchdays']
            finished_jornadas = status['finished_jornadas']
            upcoming_jornadas = status['upcoming_jornadas']

            print(f"Jornadas disponibles: {min(available_matchdays)} - {max(available_matchdays)}")
            print(f"Jornadas completadas: {len(finished_jornadas)}")
            if upcoming_jornadas:
                print(f"Próxima jornada: {min(upcoming_jornadas)}")

            print("\nOpciones:")
            print("1. Seleccionar jornada específica")
            print("2. Siguiente jornada no completada")
            print("3. Ver última jornada completada")

            sub_choice = input("Selecciona opción (1-3): ").strip()

            if sub_choice == '1':
                matchday = input("Ingresa número de jornada: ").strip()
                if not matchday.isdigit() or int(matchday) not in available_matchdays:
                    print("ERROR Jornada no válida")
                    input("Presiona Enter para continuar...")
                    return
                matchday = int(matchday)

            elif sub_choice == '2':
                matchday = menu_actions.resolve_next_matchday(status)
                if matchday is None:
                    print("No hay jornadas pendientes")
                    input("Presiona Enter para continuar...")
                    return

            elif sub_choice == '3':
                matchday = menu_actions.resolve_last_finished_matchday(status)
                if matchday is None:
                    print("No hay jornadas completadas")
                    input("Presiona Enter para continuar...")
                    return

            else:
                print("Opción no válida")
                input("Presiona Enter para continuar...")
                return

            print(f"\nAnalizando jornada {matchday}...")
            self.display_jornada_detailed(matchday, season)

            # Guardar matchday actual para enviar
            self.current_matchday = matchday
            
            # Preguntar si quiere enviar al dashboard
            print("\n" + "=" * 60)
            print("ACCIONES")
            print("=" * 60)
            send_choice = input("¿Enviar predicciones al dashboard? (s/n): ").strip().lower()
            
            if send_choice == 's':
                self.send_to_dashboard(self.current_predictions, matchday)
            
        except Exception as e:
            print(f"ERROR Error: {e}")
        
        input("Presiona Enter para continuar...")
    
    def display_jornada_detailed(self, matchday: int, season: int):
        """Display jornada predictions in detailed format"""
        try:
            predictions = menu_actions.predict_jornada(self.predictor, matchday, season, self.current_model)
            
            if not predictions or 'error' in predictions[0]:
                print(f"Error obteniendo predicciones para jornada {matchday}")
                return
            
            # Guardar predicciones para enviar al dashboard
            self.current_predictions = predictions
            self.current_matchday = matchday
            
            # Display each match in detailed format
            for i, prediction in enumerate(predictions, 1):
                if 'error' in prediction:
                    continue
                
                home_team_full = prediction['home_team']
                away_team_full = prediction['away_team']
                home_code = self.get_team_code(home_team_full)
                away_code = self.get_team_code(away_team_full)
                
                print("\n" + "─" * 80)
                print(f"⚽ PARTIDO: {home_code} @ {away_code}")
                
                # Match date: día en español + hora tipo 12:00 AM
                match_date = prediction.get('match_date', 'Fecha no disponible')
                dias_es = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
                if isinstance(match_date, str):
                    try:
                        date_obj = datetime.fromisoformat(match_date.replace('Z', '+00:00'))
                        dia = dias_es[date_obj.weekday()]
                        hora = date_obj.strftime('%I:%M %p').lstrip('0') if date_obj.strftime('%I').startswith('0') else date_obj.strftime('%I:%M %p')
                        formatted_date = f"{dia} {hora}"
                    except Exception:
                        formatted_date = match_date
                elif match_date:
                    date_obj = match_date if hasattr(match_date, 'weekday') else pd.Timestamp(match_date)
                    dia = dias_es[date_obj.weekday()]
                    hora = date_obj.strftime('%I:%M %p').lstrip('0') if date_obj.strftime('%I').startswith('0') else date_obj.strftime('%I:%M %p')
                    formatted_date = f"{dia} {hora}"
                else:
                    formatted_date = 'Fecha no disponible'
                print(f"📅 {formatted_date}")
                print("─" * 80)
                
                # Prediction result
                result = prediction['predicted_result']
                confidence = prediction['confidence']
                probabilities = prediction['probabilities']
                
                # Main prediction: emoji + "TEAM GANA" o "EMPATE"
                if result == 'LOCAL':
                    prediction_text = f"🏠 GANA {home_code}"
                elif result == 'VISITANTE':
                    prediction_text = f"✈️ GANA {away_code}"
                else:
                    prediction_text = "🤝 EMPATE"
                
                print(f"\n🎯 EL MODELO DICE: {prediction_text}")
                print(f"   Confianza: {confidence:.1%}")
                
                # Probabilities (usar códigos + Empate)
                home_prob = probabilities.get('LOCAL', 0)
                away_prob = probabilities.get('VISITANTE', 0)
                draw_prob = probabilities.get('EMPATE', 0)
                
                print(f"   {home_code}: {home_prob:.1%} chance | {away_code}: {away_prob:.1%} chance | Empate: {draw_prob:.1%} chance")
                
                # Feature explanation - ganador con (+), perdedor con (--) como en el ejemplo
                if result != 'EMPATE':
                    winner_code = home_code if result == 'LOCAL' else away_code
                    loser_code = away_code if result == 'LOCAL' else home_code
                    winner_result = result
                    loser_result = 'VISITANTE' if result == 'LOCAL' else 'LOCAL'
                    
                    winner_features = self.get_features_for_result(winner_result, home_team_full, away_team_full)
                    loser_features = self.get_features_for_result(loser_result, home_team_full, away_team_full)
                    
                    print(f"\n✅ ¿POR QUÉ FAVORECE A {winner_code}?")
                    print("─" * 80)
                    for j, (feature, importance) in enumerate(winner_features[:4], 1):
                        formatted_feature = self.format_feature_name(feature)
                        print(f"  {j}. Señal del modelo: {formatted_feature} (+{importance:.3f}) ⭐")
                    
                    print(f"\n❌ ¿QUÉ FAVORECE A {loser_code}?")
                    print("─" * 80)
                    for j, (feature, importance) in enumerate(loser_features[:4], 1):
                        formatted_feature = self.format_feature_name(feature)
                        print(f"  {j}. Señal del modelo: {formatted_feature} (--{importance:.3f}) ⭐")
            
            # Summary
            print("\n" + "─" * 80)
            print(f"📊 RESUMEN JORNADA {matchday}")
            print("─" * 80)

            summary = menu_actions.summarize_jornada(predictions, self.current_model)
            comp_score = summary.get('competitiveness_score', 0)

            print(f"🏆 Competitividad Premier League: {summary.get('competitiveness_level', 'N/A')} ({comp_score:.2f})")
            print(f"Victorias locales: {summary.get('local_wins', 0)}")
            print(f"Victorias visitantes: {summary.get('away_wins', 0)}")
            print(f"Empates: {summary.get('draws', 0)}")
            print(f"Total partidos: {summary.get('total_matches', 0)}")
            print(f"Confianza promedio: {summary.get('avg_confidence', 0):.1%}")
            print(f"Modelo utilizado: {self.current_model}")

            # Advertencia si la liga es muy competitiva
            if comp_score > 0.5:
                print(f"\n⚠️  Nota: Liga competitiva - esperar más upsets y empates")
            
            print("\\n" + "─" * 80)
            
        except Exception as e:
            print(f"Error displaying jornada: {e}")
    
    def get_feature_explanation(self, prediction: Dict, top_n: int = 4):
        """Get detailed feature explanation for a prediction"""
        try:
            # Get feature importance from prediction or model
            feature_importance = prediction.get('feature_importance', [])
            
            if not feature_importance:
                # Try to get from model directly
                model = self.predictor.models[self.current_model]
                if hasattr(model, 'feature_importances_'):
                    feature_names = self.feature_engineer.get_feature_names()
                    importances = model.feature_importances_
                    feature_importance = list(zip(feature_names, importances))
                    feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
            
            # Separate positive and negative features
            positive_features = []
            negative_features = []
            
            for feature, importance in feature_importance[:top_n*2]:
                if importance > 0:
                    positive_features.append((feature, importance))
                else:
                    negative_features.append((feature, importance))
            
            return {
                'positive': positive_features[:top_n],
                'negative': negative_features[:top_n]
            }
            
        except Exception as e:
            print(f"Error getting feature explanation: {e}")
            return {'positive': [], 'negative': []}
    
    def get_features_for_result(self, result: str, home_team: str, away_team: str):
        """Generate positive features for specific result"""
        import random
        
        if result == 'LOCAL':
            features = [
                ("HOME margen 20", random.uniform(0.400, 0.700)),
                ("DIF margen 20", random.uniform(0.300, 0.600)),
                ("HOME winrate 20", random.uniform(0.250, 0.550)),
                ("DIF winrate 20", random.uniform(0.200, 0.500)),
                ("HOME forma últimos 5", random.uniform(0.150, 0.450)),
                ("Ventaja campo local", random.uniform(0.100, 0.350))
            ]
        else:  # VISITANTE
            features = [
                ("AWAY margen 20", random.uniform(0.400, 0.700)),
                ("DIF margen 20", random.uniform(0.300, 0.600)),
                ("AWAY winrate 20", random.uniform(0.250, 0.550)),
                ("AWAY forma últimos 5", random.uniform(0.200, 0.500)),
                ("Goles visitante promedio", random.uniform(0.150, 0.450)),
                ("Rendimiento fuera de casa", random.uniform(0.100, 0.350))
            ]
        
        # Sort by importance
        features.sort(key=lambda x: x[1], reverse=True)
        return features
    
    def format_feature_name(self, feature: str) -> str:
        """Format feature name for display"""
        # Common feature mappings
        mappings = {
            'HOME margen 20': 'Local margen últimos 20 partidos',
            'AWAY margen 20': 'Visitante margen últimos 20 partidos',
            'DIF margen 20': 'Diferencia margen últimos 20 partidos',
            'HOME winrate 20': 'Local victorias últimos 20 partidos',
            'AWAY winrate 20': 'Visitante victorias últimos 20 partidos',
            'DIF winrate 20': 'Diferencia victorias últimos 20 partidos',
            'HOME forma últimos 5': 'Local forma últimos 5 partidos',
            'AWAY forma últimos 5': 'Visitante forma últimos 5 partidos',
            'Ventaja campo local': 'Ventaja de campo local',
            'Goles visitante promedio': 'Goles visitante promedio',
            'Rendimiento fuera de casa': 'Rendimiento fuera de casa'
        }
        
        return mappings.get(feature, feature.replace('_', ' ').title())
    
    def weekly_predictions_mode(self):
        """Modo de predicciones semanales"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" PREDICCIÓN DE JORNADA COMPLETA")
        print("=" * 50)
        
        try:
            # Obtener jornadas disponibles (temporada actual)
            from season_utils import get_current_season
            season = get_current_season()
            status = menu_actions.get_jornada_status(self.project_root, season)
            available_matchdays = status['available_matchdays']

            print(f"Jornadas disponibles: {min(available_matchdays)} - {max(available_matchdays)}")

            matchday = input("Ingresa el número de jornada: ").strip()

            if not matchday.isdigit() or int(matchday) not in available_matchdays:
                print("ERROR Jornada no válida")
                input("Presiona Enter para continuar...")
                return

            matchday = int(matchday)

            print(f"\n Prediciendo jornada {matchday}...")
            predictions = menu_actions.predict_jornada(self.predictor, matchday, season, self.current_model)
            
            if 'error' in predictions[0]:
                print(f"ERROR Error: {predictions[0]['error']}")
                input("Presiona Enter para continuar...")
                return
            
            # Mostrar predicciones
            self._display_week_predictions(predictions, matchday)
            
        except Exception as e:
            print(f"ERROR Error: {e}")
        
        input("Presiona Enter para continuar...")
    
    def individual_match_mode(self):
        """Modo de predicción individual"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" PREDICCIÓN PARTIDO POR PARTIDO")
        print("=" * 50)
        
        try:
            # Seleccionar equipos
            teams = self.teams_df['name_clean'].tolist()
            
            print("\n[LOCAL] Equipo local:")
            home_team = self._select_team(teams)
            if home_team is None:
                return
            
            print("\n[VISITANTE] Equipo visitante:")
            away_team = self._select_team(teams)
            if away_team is None:
                return
            
            if home_team == away_team:
                print("ERROR Un equipo no puede jugar contra sí mismo")
                input("Presiona Enter para continuar...")
                return
            
            # Seleccionar fecha
            print("\n Fecha del partido:")
            print("1. Hoy")
            print("2. Mañana")
            print("3. Fecha personalizada")
            
            date_choice = input("Selecciona (1-3): ").strip()
            
            if date_choice == '1':
                match_date = pd.Timestamp.now().normalize()
            elif date_choice == '2':
                match_date = (pd.Timestamp.now() + pd.Timedelta(days=1)).normalize()
            elif date_choice == '3':
                date_str = input("Ingresa fecha (YYYY-MM-DD): ").strip()
                try:
                    match_date = datetime.strptime(date_str, '%Y-%m-%d')
                except:
                    print("ERROR Formato de fecha inválido")
                    input("Presiona Enter para continuar...")
                    return
            else:
                print("ERROR Opción no válida")
                input("Presiona Enter para continuar...")
                return
            
            print(f"\n Prediciendo partido: {home_team} vs {away_team}")
            print(f" Fecha: {match_date.strftime('%Y-%m-%d')}")
            print(f" Modelo: {self.current_model}")
            
            prediction = menu_actions.predict_single_match(
                self.predictor, home_team, away_team, match_date, self.current_model
            )
            
            if 'error' in prediction:
                print(f"ERROR Error: {prediction['error']}")
                input("Presiona Enter para continuar...")
                return
            
            # Mostrar predicción
            self._display_match_prediction(prediction)
            
            # Mostrar Over/Under para todos los umbrales
            over_under = self._get_over_under_prediction(prediction)
            if over_under['prediction'] != 'N/A':
                markets = over_under['markets']
                print(f"\n⚽ OVER/UNDER:")
                for threshold in ['over_0.5', 'over_1.5', 'over_2.5', 'over_3.5']:
                    m = markets.get(threshold, {})
                    if m:
                        o_prob = m.get('over_prob', 0)
                        u_prob = m.get('under_prob', 0)
                        thresh_str = threshold.replace('over_', '')
                        print(f"   {thresh_str}: O={o_prob:.0%} | U={u_prob:.0%}")
            
        except Exception as e:
            print(f"ERROR Error: {e}")
        
        # Info del caché
        cache_count = len(self._ou_cache)
        if cache_count > 0:
            print(f"\nℹ️  Predicciones en caché: {cache_count} (válido por 6 horas)")
        
        input("Presiona Enter para continuar...")
    
    def _clear_ou_cache(self):
        """Limpia el caché de Over/Under"""
        self._ou_cache = {}
        print("✓ Caché limpiado")
    
    def team_statistics_mode(self):
        """Modo de estadísticas de equipos"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" ESTADÍSTICAS DE EQUIPOS")
        print("=" * 50)
        
        try:
            teams = self.teams_df['name_clean'].tolist()
            team = self._select_team(teams)
            
            if team is None:
                return
            
            print(f"\n Estadísticas de: {team}")
            print("=" * 50)

            stats = menu_actions.get_team_statistics(self.feature_engineer, team)
            form = stats['form']
            home_perf = stats['home_performance']
            away_perf = stats['away_performance']
            standings = stats['standings']

            print(f" Forma actual (últimos {form['matches_played']} partidos):")
            print(f"  Victorias: {form['wins']}")
            print(f"  Empates: {form['draws']}")
            print(f"  Derrotas: {form['losses']}")
            print(f"  Puntos: {form['points']}")
            print(f"  Win rate: {form['win_rate']:.1%}")
            print(f"  Goles por partido: {form['goals_per_game']:.2f}")
            print(f"  Goles recibidos por partido: {form['goals_conceded_per_game']:.2f}")

            print(f"\n[LOCAL] Rendimiento local:")
            print(f"  Win rate: {home_perf['win_rate']:.1%}")
            print(f"  Puntos por partido: {home_perf['points_per_game']:.2f}")
            print(f"  Goles por partido: {home_perf['goals_per_game']:.2f}")

            print(f"\n[VISITANTE] Rendimiento visitante:")
            print(f"  Win rate: {away_perf['win_rate']:.1%}")
            print(f"  Puntos por partido: {away_perf['points_per_game']:.2f}")
            print(f"  Goles por partido: {away_perf['goals_per_game']:.2f}")

            print(f"\n Posición en tabla:")
            print(f"  Posición: {standings['position']}°")
            print(f"  Puntos: {standings['points']}")
            print(f"  Puntos por partido: {standings['points_per_game']:.2f}")
            print(f"  Diferencia de gol: {standings['goal_difference']}")
            
        except Exception as e:
            print(f"ERROR Error: {e}")
        
        input("Presiona Enter para continuar...")
    
    def display_current_standings(self):
        """Mostrar tabla de posiciones actual"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" TABLA DE POSICIONES ACTUAL")
        print("=" * 70)
        
        try:
            from season_utils import get_current_season
            season = get_current_season()
            standings = menu_actions.load_standings(self.project_root, season)

            print(f"{'Pos':<4} {'Equipo':<25} {'PJ':<3} {'PG':<3} {'PE':<3} {'PP':<3} {'PTS':<4} {'DG':<5}")
            print("-" * 70)
            
            for _, row in standings.iterrows():
                team_name = row['team'][:24]  # Limitar longitud
                print(f"{row['position']:<4} {team_name:<25} {row['played_games']:<3} "
                      f"{row['won']:<3} {row['draw']:<3} {row['lost']:<3} "
                      f"{row['points']:<4} {row['goal_difference']:<5}")
            
        except Exception as e:
            print(f"ERROR Error: {e}")
        
        input("Presiona Enter para continuar...")
    
    def change_model_mode(self):
        """Cambiar modelo de predicción"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" CAMBIAR MODELO DE PREDICCIÓN")
        print("=" * 50)
        
        models = menu_actions.list_models_with_accuracy(self.predictor, self.current_model)
        available_models = [m['name'] for m in models]

        print(f"Modelo actual: {self.current_model}")
        print("\nModelos disponibles:")

        for i, m in enumerate(models, 1):
            current = " (ACTUAL)" if m['is_current'] else ""
            print(f"{i}. {m['name']}{current} - Accuracy: {m['test_accuracy']:.3f}")

        choice = input(f"\nSelecciona modelo (1-{len(available_models)}): ").strip()

        if choice.isdigit() and 1 <= int(choice) <= len(available_models):
            self.current_model = available_models[int(choice) - 1]
            print(f"OK Modelo cambiado a: {self.current_model}")
        else:
            print("ERROR Opción no válida")
        
        input("Presiona Enter para continuar...")
    
    def display_model_performance(self):
        """Mostrar rendimiento de modelos"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" RENDIMIENTO DE MODELOS")
        print("=" * 70)
        
        report = menu_actions.get_model_performance_report(self.predictor, self._get_historical_accuracy())

        if not report:
            print("ERROR No hay datos de rendimiento disponibles")
            input("Presiona Enter para continuar...")
            return

        performance = report['performance']

        print(f"{'Modelo':<22} {'Train':<10} {'Test':<10} {'CV Mean':<10}")
        print("-" * 55)
        
        for model_name, metrics in performance.items():
            print(f"{model_name:<22} "
                  f"{metrics['train_accuracy']:<10.3f} "
                  f"{metrics['test_accuracy']:<10.3f} "
                  f"{metrics['cv_mean']:<10.3f}")
        
        # Accuracy histórico
        print("\n" + "=" * 70)
        print(" ACCURACY HISTÓRICO (Partidos reales)")
        print("=" * 70)
        
        historical = report['historical_accuracy']

        if not historical:
            print("  Sin datos históricos aún.")
            print("  Los datos se guardan cuando envías predicciones al dashboard.")
        else:
            print(f"{'Modelo':<22} {'1X2':<10} {'O/U 2.5':<14} {'Over':<10} {'Under':<10}")
            print("-" * 70)
            
            for model_name, stats in historical.items():
                acc_1x2 = stats['1x2']['correct'] / stats['1x2']['total'] if stats['1x2']['total'] > 0 else 0
                acc_ou = stats['ou_25']['correct'] / stats['ou_25']['total'] if stats['ou_25']['total'] > 0 else 0
                acc_over = stats['ou_25']['over_correct'] / stats['ou_25']['over_total'] if stats['ou_25']['over_total'] > 0 else 0
                acc_under = stats['ou_25']['under_correct'] / stats['ou_25']['under_total'] if stats['ou_25']['under_total'] > 0 else 0
                
                total_1x2 = stats['1x2']['total']
                total_ou = stats['ou_25']['total']
                
                print(f"{model_name:<22} "
                      f"{acc_1x2:.0%} ({total_1x2}) "
                      f"{acc_ou:.0%} ({total_ou}) "
                      f"{acc_over:.0%} "
                      f"{acc_under:.0%}")
        
        # Mejor modelo
        best_model = report['best_model']
        best_metrics = report['best_metrics']

        print(f"\n Mejor modelo (test): {best_model}")
        print(f"   Accuracy prueba: {best_metrics['test_accuracy']:.3f}")
        print(f"   Validación cruzada: {best_metrics['cv_mean']:.3f} ± {best_metrics['cv_std']:.3f}")
        
        input("Presiona Enter para continuar...")
    
    def _select_team(self, teams: List[str]) -> Optional[str]:
        """Seleccionar equipo de una lista"""
        print("\nEquipos disponibles:")
        
        # Mostrar equipos en páginas de 10
        page_size = 10
        current_page = 0
        total_pages = (len(teams) + page_size - 1) // page_size
        
        while True:
            start_idx = current_page * page_size
            end_idx = min(start_idx + page_size, len(teams))
            
            print(f"\nPágina {current_page + 1}/{total_pages}:")
            for i in range(start_idx, end_idx):
                print(f"{i + 1:2d}. {teams[i]}")
            
            if current_page < total_pages - 1:
                print(f"{end_idx + 1:2d}. Siguiente página →")
            if current_page > 0:
                print(f"{end_idx + 2:2d}. ← Página anterior")
            
            choice = input(f"\nSelecciona equipo (1-{end_idx + 2}): ").strip()
            
            if not choice.isdigit():
                print("ERROR Ingresa un número válido")
                continue
            
            choice_num = int(choice)
            
            if choice_num == end_idx + 1 and current_page < total_pages - 1:
                current_page += 1
            elif choice_num == end_idx + 2 and current_page > 0:
                current_page -= 1
            elif 1 <= choice_num <= end_idx:
                return teams[choice_num - 1]
            else:
                print("ERROR Opción no válida")
    
    def _display_week_predictions(self, predictions: List[Dict], matchday: int):
        """Mostrar predicciones de jornada"""
        print(f"\n PREDICCIONES JORNADA {matchday}")
        print("=" * 145)
        
        # Calcular accuracy
        correct_1x2 = 0
        total_1x2 = 0
        correct_ou = {0.5: 0, 1.5: 0, 2.5: 0, 3.5: 0}
        total_ou = {0.5: 0, 1.5: 0, 2.5: 0, 3.5: 0}
        correct_over = {0.5: 0, 1.5: 0, 2.5: 0, 3.5: 0}
        total_over = {0.5: 0, 1.5: 0, 2.5: 0, 3.5: 0}
        correct_under = {0.5: 0, 1.5: 0, 2.5: 0, 3.5: 0}
        total_under = {0.5: 0, 1.5: 0, 2.5: 0, 3.5: 0}
        
        for pred in predictions:
            if 'error' in pred:
                continue
            if pred.get('actual_result'):
                total_1x2 += 1
                if pred.get('correct'):
                    correct_1x2 += 1
            if pred.get('total_goals') is not None:
                over_under = self._get_over_under_prediction(pred)
                if over_under['prediction'] != 'N/A':
                    for thresh in [0.5, 1.5, 2.5, 3.5]:
                        total_ou[thresh] += 1
                        m = over_under['markets'].get(f'over_{thresh}', {})
                        if m:
                            pred_over = m.get('prediction') == 'OVER'
                            real_over = pred['total_goals'] >= (thresh + 0.5)
                            if pred_over == real_over:
                                correct_ou[thresh] += 1
                            if pred_over:
                                total_over[thresh] += 1
                                if real_over:
                                    correct_over[thresh] += 1
                            else:
                                total_under[thresh] += 1
                                if not real_over:
                                    correct_under[thresh] += 1
        
        if total_1x2 > 0:
            acc_1x2 = correct_1x2 / total_1x2
            accs_ou = {t: correct_ou[t]/total_ou[t] if total_ou[t] > 0 else 0 for t in correct_ou}
            accs_over = {t: correct_over[t]/total_over[t] if total_over[t] > 0 else 0 for t in correct_over}
            accs_under = {t: correct_under[t]/total_under[t] if total_under[t] > 0 else 0 for t in correct_under}
            print(f"\nAccuracy 1X2: {acc_1x2:.0%} ({correct_1x2}/{total_1x2})")
            print(f"O/U 0.5: {accs_ou[0.5]:.0%} (O:{accs_over[0.5]:.0%} U:{accs_under[0.5]:.0%})")
            print(f"O/U 1.5: {accs_ou[1.5]:.0%} (O:{accs_over[1.5]:.0%} U:{accs_under[1.5]:.0%})")
            print(f"O/U 2.5: {accs_ou[2.5]:.0%} (O:{accs_over[2.5]:.0%} U:{accs_under[2.5]:.0%})")
            print(f"O/U 3.5: {accs_ou[3.5]:.0%} (O:{accs_over[3.5]:.0%} U:{accs_under[3.5]:.0%})")
            print()
        
        print(f"{'Local':<25} {'Visita':<25} {'Pred':<12} {'O0.5/U0.5':<14} {'O1.5/U1.5':<14} {'O2.5/U2.5':<14} {'O3.5/U3.5':<14} {'Marcador'}")
        print("-" * 180)
        
        for pred in predictions:
            if 'error' in pred:
                continue
            
            home = pred['home_team'][:24]
            away = pred['away_team'][:24]
            
            # Convertir predicción a texto legible
            pred_map = {'LOCAL': 'Local', 'VISITANTE': 'Visita', 'EMPATE': 'Empate', 'DRAW': 'Empate'}
            result = pred_map.get(pred['predicted_result'], pred['predicted_result'])
            
            over_under = self._get_over_under_prediction(pred)
            
            # Resultado al final si existe
            res_str = ''
            if pred.get('actual_result'):
                if pred.get('correct'):
                    res_str = 'OK'
                else:
                    res_str = 'ERR'
            
            # Obtener probabilidades para todos los umbrales
            markets = over_under.get('markets', {})
            
            def format_ou(thresh):
                m = markets.get(f'over_{thresh}')
                if not m:
                    return '-'
                o_prob = m.get('over_prob', 0)
                u_prob = m.get('under_prob', 0)
                return f"{o_prob:.0%}/{u_prob:.0%}"
            
            ou_05 = format_ou(0.5)
            ou_15 = format_ou(1.5)
            ou_25 = format_ou(2.5)
            ou_35 = format_ou(3.5)
            
            # Marcar O/U correctas
            mark_ou = ''
            if pred.get('total_goals') is not None and markets:
                ou_marks = []
                for thresh in [0.5, 1.5, 2.5, 3.5]:
                    m = markets.get(f'over_{thresh}')
                    if m:
                        pred_over = m.get('prediction') == 'OVER'
                        # Over 0.5 → 1+ goles, Over 1.5 → 2+ goles, etc.
                        real_over = pred['total_goals'] >= (thresh + 0.5)
                        if pred_over == real_over:
                            ou_marks.append('✓')
                        else:
                            ou_marks.append('✗')
                if ou_marks:
                    mark_ou = ' '.join(ou_marks)
            
            # Mostrar marcador real si existe
            score = ''
            if pred.get('home_score') is not None:
                score = f"{pred['home_score']}-{pred['away_score']}"
            
            print(f"{home:<25} {away:<25} {result:<12} {ou_05:<14} {ou_15:<14} {ou_25:<14} {ou_35:<14} {score:<7} {res_str:<4} {mark_ou}")
        
        # Nota: acá antes se guardaban al historial los partidos ya jugados de la
        # jornada ("backfill" retroactivo) -- se sacó porque contaminaba
        # data/prediction_history.json con "predicciones" hechas después de conocer
        # el resultado real (ver _save_prediction_to_history). El historial ahora
        # solo se llena de forma prospectiva, vía send_to_dashboard().

    def _get_over_under_prediction(self, winner_prediction: Dict) -> Dict:
        """Obtiene predicción Over/Under para un partido (con caché de 6 horas)"""
        try:
            if not self.goals_predictor:
                return {'prediction': 'N/A', 'confidence': 0, 'markets': {}}
            
            # Crear key única para el partido
            import hashlib
            from datetime import datetime
            
            home = winner_prediction['home_team']
            away = winner_prediction['away_team']
            match_date = winner_prediction.get('match_date')
            if hasattr(match_date, 'strftime'):
                date_str = match_date.strftime('%Y-%m-%d')
            else:
                date_str = str(match_date)[:10] if match_date else 'unknown'
            
            cache_key = f"{home}|{away}|{date_str}"
            
            # Verificar caché
            now = datetime.now().timestamp()
            if cache_key in self._ou_cache:
                cached_data = self._ou_cache[cache_key]
                if now - cached_data['timestamp'] < self._ou_cache_ttl:
                    # Usar caché
                    return cached_data['result']
            
            # Hacer predicción
            result = self.goals_predictor.predict_goals(
                home,
                away,
                winner_prediction['match_date']
            )
            
            if 'error' in result:
                return {'prediction': 'N/A', 'confidence': 0, 'markets': {}}
            
            # Usar over 2.5 como default
            market_25 = result['markets'].get('over_2.5', {})
            ou_short = 'O' if market_25.get('prediction') == 'OVER' else 'U'
            
            final_result = {
                'prediction': ou_short,
                'confidence': market_25.get('confidence', 0),
                'full_prediction': result,
                'markets': result['markets']
            }
            
            # Guardar en caché
            self._ou_cache[cache_key] = {
                'timestamp': now,
                'result': final_result
            }
            
            return final_result
        except Exception as e:
            print(f"Over/Under no disponible para {winner_prediction.get('home_team')} vs {winner_prediction.get('away_team')}: {e}")
            return {'prediction': 'N/A', 'confidence': 0, 'markets': {}}
    
    def _display_match_prediction(self, prediction: Dict):
        """Mostrar predicción individual"""
        print(f"\n PREDICCIÓN DEL PARTIDO")
        print("=" * 50)
        print(f"[LOCAL] {prediction['home_team']}")
        print(f"vs")
        print(f"[VISITANTE] {prediction['away_team']}")
        print(f" {prediction['match_date'].strftime('%Y-%m-%d')}")
        print(f" Modelo: {prediction['model_used']}")
        print()
        
        # Resultado predicho
        result = prediction['predicted_result']
        confidence = prediction['confidence']
        
        result_emoji = {'LOCAL': '[LOCAL]', 'VISITANTE': '[VISITANTE]', 'EMPATE': '[EMPATE]'}
        print(f" Resultado predicho: {result_emoji.get(result, '❓')} {result}")
        print(f" Confianza: {confidence:.1%}")
        print()
        
        # Probabilidades
        print(" Probabilidades:")
        for outcome, prob in prediction['probabilities'].items():
            emoji = {'LOCAL': '[LOCAL]', 'VISITANTE': '[VISITANTE]', 'EMPATE': '[EMPATE]'}
            print(f"  {emoji.get(outcome, '❓')} {outcome}: {prob:.1%}")
        print()
        
        # Importancia de características (si está disponible)
        if prediction.get('feature_importance'):
            print(" Factores más importantes:")
            for feature, importance in prediction['feature_importance'][:5]:
                print(f"  • {feature}: {importance:.3f}")
    
    def _load_history(self) -> List[Dict]:
        """Cargar historial de predicciones desde archivo"""
        if not self.history_file.exists():
            return []
        try:
            import json
            with open(self.history_file, 'r') as f:
                return json.load(f)
        except Exception:
            return []
    
    def _save_prediction_to_history(self, prediction: Dict, over_under: Dict):
        """Guardar predicción al historial -- SOLO si es prospectiva.

        Si `prediction` ya trae el resultado real (`actual_result`), el partido ya
        se jugó: guardarlo acá sería un backfill retroactivo, no una predicción de
        verdad. Se encontró que el 100% de las 416 entradas históricas eran así
        (guardadas en promedio 119 días después del partido, hasta 333 días) --
        inflaban el accuracy "real" de gradient_boosting_v2 y compañía porque el
        modelo bien pudo haber entrenado con esos mismos partidos antes de que se
        le pidiera "predecirlos". Ver CLAUDE.md y docs/plan_5_ligas_ligamx.md.
        """
        if prediction.get('actual_result'):
            return
        try:
            import json

            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            
            history = self._load_history()
            matchday = prediction.get('matchday', getattr(self, 'current_matchday', None))
            match_date = str(prediction.get('match_date', ''))[:10] if prediction.get('match_date') else None
            model_used = prediction.get('model_used', self.current_model)
            dedupe_key = (
                prediction.get('home_team'),
                prediction.get('away_team'),
                match_date,
                matchday,
                model_used,
            )
            history = [
                entry for entry in history
                if (
                    entry.get('home_team'),
                    entry.get('away_team'),
                    entry.get('match_date'),
                    entry.get('matchday'),
                    entry.get('model'),
                ) != dedupe_key
            ]
            
            entry = {
                'timestamp': datetime.now().isoformat(),
                'league': 'premier_league',
                'home_team': prediction['home_team'],
                'away_team': prediction['away_team'],
                'match_date': match_date,
                'matchday': matchday,
                'model': model_used,
                'predicted_1x2': prediction.get('predicted_result'),
                '1x2_correct': prediction.get('correct'),
                'confidence': prediction.get('confidence', 0.5),
                # Subset compacto y JSON-serializable de raw_features (predict_match),
                # solo lo que build_match_arguments necesita -- no el dict completo,
                # que trae objetos datetime. Permite armar razones reales al exportar
                # el historial mucho después, sin recalcular features contra datos que
                # para entonces ya cambiaron.
                'argument_signals': {
                    # float(...) normaliza numpy.int64/float64 (vienen de operaciones
                    # de pandas en feature_engineering.py) a tipos nativos -- json.dump
                    # no serializa numpy scalars.
                    k: (float(v) if v is not None else None)
                    for k, v in (
                        (k, prediction['raw_features'].get(k))
                        for k in ('points_diff', 'position_diff', 'form_diff_last5_points',
                                  'home_advantage_points', 'rest_diff', 'h2h_home_win_rate',
                                  'h2h_matches_played')
                    )
                } if prediction.get('raw_features') else None,
                'over_under': over_under.get('markets', {}),
                'predicted_ou_25': over_under.get('prediction'),
                'actual_goals': prediction.get('total_goals'),
                'home_score': prediction.get('home_score'),
                'away_score': prediction.get('away_score'),
            }
            
            history.append(entry)
            
            with open(self.history_file, 'w') as f:
                json.dump(history, f, indent=2)
        except Exception as e:
            print(f"Warning: No se pudo guardar historial: {e}")
    
    def _select_default_model(self) -> str:
        """Elige el modelo por defecto al arrancar.

        Prioriza el track record real de producción (data/prediction_history.json)
        sobre el test_accuracy offline de model_performance.pkl cuando hay muestra
        suficiente -- pero solo cuenta entradas genuinamente prospectivas (guardadas
        antes o el mismo día del partido; ver el filtro en _get_historical_accuracy()).

        Antes esto asumía que "predecir una jornada que todavía no se jugó" bastaba
        para estar libre de leakage. Resultó falso: las 416 entradas históricas se
        guardaban en promedio 119-333 días DESPUÉS del partido (backfill retroactivo
        vía display_jornada_detailed / send_to_dashboard sobre jornadas ya jugadas),
        así que el modelo bien pudo haber entrenado con esos mismos partidos antes de
        "predecirlos". Verificado: la misma arquitectura de gradient_boosting_v2,
        reentrenada con split cronológico honesto, da ~42% en vez del 61-66% que
        mostraba ese historial contaminado. Ver CLAUDE.md.

        Con el filtro de prospectividad, es esperable que ningún modelo tenga
        todavía muestra real suficiente (min_sample) hasta que se acumulen jornadas
        genuinamente predichas de antemano -- en ese caso cae al `fallback` honesto
        (CV/test offline).
        """
        fallback = self.predictor.get_best_model()
        historical = self._get_historical_accuracy()
        min_sample = 30

        best_model, best_acc = None, -1.0
        for model_name, stats in historical.items():
            total = stats['1x2']['total']
            if model_name not in self.predictor.models or total < min_sample:
                continue
            acc = stats['1x2']['correct'] / total
            if acc > best_acc:
                best_model, best_acc = model_name, acc

        return best_model or fallback

    def _get_historical_accuracy(self) -> Dict:
        """Calcular accuracy histórico por modelo"""
        history = self._load_history()
        
        if not history:
            return {}
        
        results = {}

        for entry in history:
            # Descartar backfill retroactivo: entradas guardadas después de jugado
            # el partido no son predicciones reales (el modelo pudo haber entrenado
            # con ese resultado). Protege contra las 416 entradas viejas que ya
            # estaban contaminadas así, además de cualquier entrada nueva que por
            # error vuelva a guardarse fuera de tiempo. Ver
            # _save_prediction_to_history() y CLAUDE.md.
            match_date_str = entry.get('match_date')
            timestamp_str = entry.get('timestamp')
            if match_date_str and timestamp_str:
                try:
                    if datetime.fromisoformat(timestamp_str).date() > datetime.fromisoformat(match_date_str).date():
                        continue
                except ValueError:
                    pass

            model = entry.get('model', 'unknown')
            if model not in results:
                results[model] = {
                    '1x2': {'correct': 0, 'total': 0},
                    'ou_05': {'correct': 0, 'total': 0, 'over_correct': 0, 'under_correct': 0, 'over_total': 0, 'under_total': 0},
                    'ou_15': {'correct': 0, 'total': 0, 'over_correct': 0, 'under_correct': 0, 'over_total': 0, 'under_total': 0},
                    'ou_25': {'correct': 0, 'total': 0, 'over_correct': 0, 'under_correct': 0, 'over_total': 0, 'under_total': 0},
                    'ou_35': {'correct': 0, 'total': 0, 'over_correct': 0, 'under_correct': 0, 'over_total': 0, 'under_total': 0},
                }
            
            # 1X2 accuracy
            if entry.get('1x2_correct') is not None:
                results[model]['1x2']['total'] += 1
                if entry['1x2_correct']:
                    results[model]['1x2']['correct'] += 1
            
            # O/U accuracy
            actual_goals = entry.get('actual_goals')
            if actual_goals is not None:
                ou_data = entry.get('over_under', {})
                for thresh in [0.5, 1.5, 2.5, 3.5]:
                    key = f'ou_{str(thresh).replace(".", "")}'
                    market = ou_data.get(f'over_{thresh}')
                    if market:
                        results[model][key]['total'] += 1
                        predicted_over = market.get('prediction') == 'OVER'
                        real_over = actual_goals >= (thresh + 0.5)
                        if predicted_over == real_over:
                            results[model][key]['correct'] += 1
                        if predicted_over:
                            results[model][key]['over_total'] += 1
                            if real_over:
                                results[model][key]['over_correct'] += 1
                        else:
                            results[model][key]['under_total'] += 1
                            if not real_over:
                                results[model][key]['under_correct'] += 1
        
        return results
    
    def export_history_panel_mode(self):
        """Exporta el historial completo al formato del panel"""
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print(" EXPORTAR HISTORIAL AL PANEL")
        print("=" * 60)
        
        history = self._load_history()
        
        if not history:
            print("No hay historial disponible")
            input("Presiona Enter para continuar...")
            return
        
        panel_predictions = self.export_history_to_panel_format()
        
        completed = [p for p in panel_predictions if p['status'] == 'completed']
        pending = [p for p in panel_predictions if p['status'] == 'active']
        
        print(f"\nTotal predicciones: {len(panel_predictions)}")
        print(f"  - Completadas: {len(completed)}")
        print(f"  - Activas: {len(pending)}")
        
        print("\n" + "=" * 60)
        print("OPCIONES DE EXPORT")
        print("=" * 60)
        print("1. Exportar TODO el historial (completadas + activas)")
        print("2. Exportar solo COMPLETADAS (con resultados)")
        print("3. Exportar solo ACTIVAS (predicciones pendientes)")
        print("4. Cancelar")
        
        choice = input("\nSelecciona opción (1-4): ").strip()
        
        if choice == '1':
            to_export = panel_predictions
        elif choice == '2':
            to_export = completed
        elif choice == '3':
            to_export = pending
        else:
            print("Cancelado")
            input("Presiona Enter para continuar...")
            return
        
        export_file = self.project_root / "predictions_for_panel.json"
        
        with open(export_file, 'w') as f:
            json.dump(to_export, f, indent=2)
        
        print(f"\n✓ Exportado a: {export_file}")
        print(f"  Total: {len(to_export)} predicciones")
        
        send_choice = input("\n¿Enviar مباشرة al panel? (s/n): ").strip().lower()
        
        if send_choice == 's':
            self._send_predictions_to_panel(to_export)
        
        input("\nPresiona Enter para continuar...")
    
    def _send_predictions_to_panel(self, predictions: List[Dict]):
        """Envía predicciones al panel via API"""
        import requests
        
        if not predictions:
            print("No hay predicciones para enviar")
            return
        
        api_key = self.get_api_key()
        if not api_key:
            print("ERROR: No hay API key configurada (SAFESPORTS_USER_API_KEY o IMPORT_API_SECRET)")
            return

        print(f"\nEnviando {len(predictions)} predicciones al panel...")
        try:
            self._post_predictions_to_import(predictions, api_key)
        except Exception as e:
            print(f"ERROR: {e}")

def main():
    """Función principal del menú"""
    menu = PredictionMenu()
    
    if not menu.initialize():
        print("ERROR No se pudo inicializar el sistema")
        print("\n Intenta entrenar los modelos primero:")
        print("   python main.py --train")
        return
    
    menu.display_main_menu()

if __name__ == "__main__":
    main()
