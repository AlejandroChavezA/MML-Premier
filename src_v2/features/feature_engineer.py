"""
Feature Engineer
==============
Crea features para modelos de ML desde datos limpios.

Dependencias:
- pandas, numpy
- Depende de: data.cleaned

Salida:
- DataFrame con features numéricas para modelos
"""

import bisect
import pandas as pd
import numpy as np
import re
import glob
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from season_utils import get_current_season

ELO_K_FACTOR = 20.0
ELO_HOME_ADVANTAGE = 60.0
ELO_INITIAL_RATING = 1500.0


class FeatureEngineer:
    """Ingeniero de features para predicción de partidos"""
    
    def __init__(self, data_dir: str = "data/cleaned", extra_features: Optional[List[str]] = None):
        """`extra_features`: features opcionales, no todas las ligas las quieren
        (ver core/league_config.py::LeagueConfig.extra_features, config/leagues/*.yaml).
        'elo' -- valida en el holdout de Liga MX (48.2% -> 51.4%) pero no en el de
        Premier (dentro del margen de ruido, muy poca historia cargada para que el
        Elo diferencie equipos todavía -- ver experiments/premier_outcome_leaderboard.jsonl
        fase "ablation"). Sin este toggle, `elo_diff` se calculaba para cualquier liga y
        solo "no aplicaba" porque el modelo guardado no lo tenia en su `feature_cols` --
        correcto por accidente, no por diseño.
        'odds' -- probabilidad implícita de mercado (`src/build_premier_odds_dataset.py`,
        football-data.co.uk). A diferencia de 'elo'/standings, NO es point-in-time: la
        cuota de un partido es información legítimamente disponible antes de jugarse, no
        fuga de un resultado futuro.
        """
        self.data_dir = Path(data_dir)
        self.extra_features = set(extra_features or [])
        self.matches_by_season: Dict[int, pd.DataFrame] = {}
        self.standings_by_season: Dict[int, pd.DataFrame] = {}
        self.current_season = None
        self.teams: pd.DataFrame = None
    
    def load_data(self) -> bool:
        """Cargar todos los datos necesarios (todas las temporadas disponibles)."""
        try:
            self.matches_by_season = {}
            self.standings_by_season = {}

            for f in glob.glob(str(self.data_dir / "matches_*_cleaned.csv")):
                m = re.search(r"matches_(\d{4})_cleaned\.csv", os.path.basename(f))
                if not m:
                    continue
                year = int(m.group(1))
                df = pd.read_csv(f)
                df['date'] = pd.to_datetime(df['date'], utc=True).dt.tz_localize(None)
                df['status'] = df['status'].astype(str).str.strip().str.upper()
                self.matches_by_season[year] = df

            for f in glob.glob(str(self.data_dir / "standings_*_cleaned.csv")):
                m = re.search(r"standings_(\d{4})_cleaned\.csv", os.path.basename(f))
                if not m:
                    continue
                year = int(m.group(1))
                self.standings_by_season[year] = pd.read_csv(f)

            if not self.matches_by_season:
                raise FileNotFoundError("No se encontraron archivos matches_*_cleaned.csv")

            # Cacheado una sola vez acá: _all_matches() se llamaba (sin cachear) hasta 9 veces
            # por cada create_match_features() -- 2x en get_team_form_detailed, 2x en
            # get_venue_performance, 2x en get_rest_days, 1x en get_head_to_head, más las
            # respectivas de get_team_form llamado desde get_team_form_detailed -- cada una
            # re-concatenando las ~17 temporadas cargadas desde cero. matches_by_season no se
            # muta después de load_data(), así que este cache es válido por el ciclo de vida
            # completo de la instancia.
            self._all_matches_df = pd.concat(list(self.matches_by_season.values())).sort_values('date').reset_index(drop=True)

            # current_season = ultima temporada CON partidos FINISHED (no la maxima cargada,
            # que podria ser la proxima temporada vacia, ej. 2026 con played_games=0)
            finished_by_season = {
                y: int((df['status'] == 'FINISHED').sum())
                for y, df in self.matches_by_season.items()
            }
            candidates = [y for y, n in finished_by_season.items() if n > 0]
            self.current_season = max(candidates) if candidates else max(self.matches_by_season.keys())

            # Standings de referencia = current_season; si tiene NaN (temporada vacia),
            # usar la ultima standings con datos reales.
            self._standings_ref_season = self.current_season
            if self.current_season in self.standings_by_season:
                ref = self.standings_by_season[self.current_season]
                if ref['points_per_game'].isna().all():
                    finished_standings = [y for y in self.standings_by_season
                                          if not self.standings_by_season[y]['points_per_game'].isna().all()]
                    if finished_standings:
                        self._standings_ref_season = max(finished_standings)

            teams_path = self.data_dir / "teams_cleaned.csv"
            if teams_path.exists():
                self.teams = self._load_csv("teams_cleaned.csv")
            else:
                # Liga sin teams_cleaned.csv propio (ej. Liga MX): derivar la lista
                # de equipos directamente de los partidos ya cargados.
                all_teams = set()
                for df in self.matches_by_season.values():
                    all_teams |= set(df['home_team']) | set(df['away_team'])
                fallback_teams = sorted(all_teams)
                self.teams = pd.DataFrame({'name': fallback_teams, 'name_clean': fallback_teams})

            self._load_odds()

            print(f"✅ Datos cargados: temporadas {sorted(self.matches_by_season)} | "
                  f"actual: {self.current_season}")
            return True
        except Exception as e:
            print(f"❌ Error cargando datos: {e}")
            return False

    def _load_odds(self) -> None:
        """Cuotas 1X2 (mercado) indexadas por (home_team, away_team, fecha).

        Opcional: solo existe hoy para Liga MX (data/ligamx/cleaned/odds_*.csv,
        ver src/build_ligamx_betexplorer_odds_dataset.py). Cobertura real
        incompleta en temporadas viejas (2020-2024 ronda el 15%, huecos del
        scraper de origen) pero casi completa en 2025-2026 -- por eso
        get_odds_features() devuelve un flag `has_odds` en vez de inventar un
        33/33/33 indistinguible de un partido parejo de verdad.
        """
        self._odds_index: Dict[tuple, Tuple[float, float, float]] = {}
        for f in glob.glob(str(self.data_dir / "odds_*.csv")):
            df = pd.read_csv(f)
            required = {'home_team', 'away_team', 'date', 'odd_home', 'odd_draw', 'odd_away'}
            if not required.issubset(df.columns):
                continue
            df['date'] = pd.to_datetime(df['date'])
            for _, r in df.iterrows():
                key = (r['home_team'], r['away_team'], r['date'].date())
                self._odds_index[key] = (float(r['odd_home']), float(r['odd_draw']), float(r['odd_away']))

    def get_odds_features(self, home: str, away: str, date: datetime) -> Dict:
        """Probabilidad implícita del mercado (de-vig) para un partido, si hay cuota."""
        key = (home, away, pd.Timestamp(date).date())
        odds = self._odds_index.get(key) if hasattr(self, '_odds_index') else None
        if odds is None:
            return {'odds_home_prob': 0.0, 'odds_draw_prob': 0.0, 'odds_away_prob': 0.0, 'has_odds': 0}

        odd_home, odd_draw, odd_away = odds
        inv = [1.0 / odd_home, 1.0 / odd_draw, 1.0 / odd_away]
        overround = sum(inv)
        return {
            'odds_home_prob': inv[0] / overround,
            'odds_draw_prob': inv[1] / overround,
            'odds_away_prob': inv[2] / overround,
            'has_odds': 1,
        }

    def _historical_matches(self):
        return pd.concat([
            v for k, v in self.matches_by_season.items() if k != self.current_season
        ]) if len(self.matches_by_season) > 1 else pd.DataFrame()

    def _all_matches(self):
        return self._all_matches_df

    def _load_csv(self, filename: str) -> pd.DataFrame:
        """Cargar CSV con validación"""
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"No se encontró: {path}")
        return pd.read_csv(path)
    
    def get_team_form(self, team: str, date: datetime, n_games: int = 5) -> Dict:
        """Calcular forma reciente de un equipo"""
        historical = self._all_matches()
        
        team_matches = historical[
            ((historical['home_team'] == team) | (historical['away_team'] == team)) &
            (historical['date'] < date) &
            (historical['status'] == 'FINISHED')
        ].sort_values('date', ascending=False).head(n_games)
        
        if len(team_matches) == 0:
            return self._default_form()
        
        wins = draws = losses = goals_for = goals_against = 0
        
        for _, m in team_matches.iterrows():
            is_home = m['home_team'] == team
            team_goals = m['home_score'] if is_home else m['away_score']
            opp_goals = m['away_score'] if is_home else m['home_score']
            
            goals_for += team_goals
            goals_against += opp_goals
            
            if team_goals > opp_goals:
                wins += 1
            elif team_goals == opp_goals:
                draws += 1
            else:
                losses += 1
        
        return {
            'matches_played': len(team_matches),
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'goals_for': goals_for,
            'goals_against': goals_against,
            'points': wins * 3 + draws,
            'win_rate': wins / len(team_matches),
            'goals_per_game': goals_for / len(team_matches),
            'goals_conceded_per_game': goals_against / len(team_matches),
        }
    
    def get_team_form_detailed(self, team: str, date: datetime, n_games: int = 5) -> Dict:
        """Forma detallada con rachas"""
        form = self.get_team_form(team, date, n_games)
        # Completar solo las claves faltantes sin pisar los valores reales
        defaults = self._default_form()
        defaults.update(form)
        form = defaults
        
        historical = self._all_matches()
        
        team_matches = historical[
            ((historical['home_team'] == team) | (historical['away_team'] == team)) &
            (historical['date'] < date) &
            (historical['status'] == 'FINISHED')
        ].sort_values('date', ascending=False).head(n_games)
        
        unbeaten = 0
        for _, m in team_matches.iterrows():
            is_home = m['home_team'] == team
            team_goals = m['home_score'] if is_home else m['away_score']
            opp_goals = m['away_score'] if is_home else m['home_score']
            
            if team_goals >= opp_goals:
                unbeaten += 1
            else:
                break
        
        form['unbeaten_streak'] = unbeaten
        form['clean_sheets'] = sum(
            1 for _, m in team_matches.iterrows()
            if (m['away_score'] if m['home_team'] == team else m['home_score']) == 0
        )
        
        return form
    
    def get_venue_performance(self, team: str, venue: str, date: datetime, n_games: int = 10) -> Dict:
        """Rendimiento local/visitante"""
        all_matches = self._all_matches()
        
        if venue == 'home':
            team_mask = all_matches['home_team'] == team
            team_score_col = 'home_score'
            opp_score_col = 'away_score'
        else:
            team_mask = all_matches['away_team'] == team
            team_score_col = 'away_score'
            opp_score_col = 'home_score'
        
        venue_matches = all_matches[
            team_mask &
            (all_matches['date'] < date) &
            (all_matches['status'] == 'FINISHED')
        ].sort_values('date', ascending=False).head(n_games)
        
        if len(venue_matches) == 0:
            return self._default_venue(venue)
        
        wins = draws = losses = goals_for = goals_against = 0
        
        for _, m in venue_matches.iterrows():
            goals_for += m[team_score_col]
            goals_against += m[opp_score_col]
            
            if m[team_score_col] > m[opp_score_col]:
                wins += 1
            elif m[team_score_col] == m[opp_score_col]:
                draws += 1
            else:
                losses += 1
        
        return {
            'matches_played': len(venue_matches),
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'goals_for': goals_for,
            'goals_against': goals_against,
            'points': wins * 3 + draws,
            'win_rate': wins / len(venue_matches),
            'goals_per_game': goals_for / len(venue_matches),
            'goals_conceded_per_game': goals_against / len(venue_matches),
            'points_per_game': (wins * 3 + draws) / len(venue_matches),
        }
    
    def get_head_to_head(self, home: str, away: str, date: datetime, n_games: int = 5) -> Dict:
        """Estadísticas head-to-head"""
        all_matches = self._all_matches()
        
        h2h = all_matches[
            (((all_matches['home_team'] == home) & (all_matches['away_team'] == away)) |
             ((all_matches['home_team'] == away) & (all_matches['away_team'] == home))) &
            (all_matches['date'] < date) &
            (all_matches['status'] == 'FINISHED')
        ].sort_values('date', ascending=False).head(n_games)
        
        if len(h2h) == 0:
            return {'matches': 0, 'home_wins': 0, 'away_wins': 0, 'draws': 0}
        
        home_wins = away_wins = draws = 0
        
        for _, m in h2h.iterrows():
            if m['home_team'] == home:
                if m['home_score'] > m['away_score']:
                    home_wins += 1
                elif m['home_score'] < m['away_score']:
                    away_wins += 1
                else:
                    draws += 1
            else:
                if m['away_score'] > m['home_score']:
                    home_wins += 1
                elif m['away_score'] < m['home_score']:
                    away_wins += 1
                else:
                    draws += 1
        
        return {'matches': len(h2h), 'home_wins': home_wins, 'away_wins': away_wins, 'draws': draws}
    
    def _standings_table(self, finished: pd.DataFrame) -> pd.DataFrame:
        """Tabla de posiciones calculada al vuelo desde un set de partidos FINISHED
        (misma logica que _build_standings en los scripts de build de Liga MX)."""
        cols = ['team', 'position', 'played', 'points', 'gd', 'win_rate', 'points_pg', 'gf_pg', 'ga_pg']
        if finished.empty:
            return pd.DataFrame(columns=cols)

        teams = sorted(set(finished['home_team']) | set(finished['away_team']))
        rows = []
        for team in teams:
            home = finished[finished['home_team'] == team]
            away = finished[finished['away_team'] == team]
            played = len(home) + len(away)
            wins = int((home['home_score'] > home['away_score']).sum() + (away['away_score'] > away['home_score']).sum())
            draws = int((home['home_score'] == home['away_score']).sum() + (away['away_score'] == away['home_score']).sum())
            gf = int(home['home_score'].sum() + away['away_score'].sum())
            ga = int(home['away_score'].sum() + away['home_score'].sum())
            points = wins * 3 + draws
            rows.append({
                'team': team, 'played': played, 'points': points, 'gd': gf - ga,
                'win_rate': wins / played if played else 0.0,
                'points_pg': points / played if played else 0.0,
                'gf_pg': gf / played if played else 0.0,
                'ga_pg': ga / played if played else 0.0,
            })

        table = pd.DataFrame(rows)
        table.sort_values(['points', 'gd', 'gf_pg', 'team'], ascending=[False, False, False, True], inplace=True)
        table.reset_index(drop=True, inplace=True)
        table.insert(1, 'position', range(1, len(table) + 1))
        return table

    def _get_standings_table(self, date: datetime = None, season_year: int = None, phase: str = None) -> pd.DataFrame:
        """Arma la tabla de posiciones point-in-time completa (todas las filas).

        Separado de get_standings() para que create_match_features() pueda pedirla
        UNA vez por partido y sacar la fila de local y visitante de la misma tabla,
        en vez de que get_standings() la reconstruya dos veces (una por equipo) --
        _standings_table() es ~69% del tiempo total de create_match_features()
        (ver profiling de la sesión), y para un mismo partido la tabla de local y
        visitante es exactamente la misma tabla.
        """
        if date is None or season_year is None:
            ref_season = getattr(self, '_standings_ref_season', self.current_season)
            if ref_season not in self.matches_by_season:
                return self._standings_table(pd.DataFrame())
            season_df = self.matches_by_season[ref_season]
            finished = season_df[season_df['status'] == 'FINISHED']
        else:
            if season_year not in self.matches_by_season:
                return self._standings_table(pd.DataFrame())
            season_df = self.matches_by_season[season_year]
            finished = season_df[(season_df['status'] == 'FINISHED') & (season_df['date'] < date)]
            if phase is not None and 'phase' in season_df.columns:
                # startswith tolerante, no ==: el dato guarda 'apertura'/'clausura'
                # completo, pero llamadores como get_current_phase() (season_utils.py)
                # y el --phase de run.py mandan 'AP'/'CL' -- mismo criterio que ya usa
                # predict_week.py::_filter_matchday y get_jornada_status() (menu_actions.py)
                # para esto mismo, así los tres no quedan inconsistentes entre sí.
                finished = finished[
                    finished['phase'].astype(str).str.lower().str.startswith(phase.lower())
                ]

        return self._standings_table(finished)

    def _extract_team_standings(self, table: pd.DataFrame, team: str) -> Dict:
        """Fila de un equipo dentro de una tabla ya armada por _get_standings_table()."""
        row = table[table['team'] == team]
        if row.empty:
            return self._default_standings()

        r = row.iloc[0]
        return {
            'position': int(r['position']),
            'points': int(r['points']),
            'played': int(r['played']),
            'win_rate': float(r['win_rate']),
            'goals_for_pg': float(r['gf_pg']),
            'goals_against_pg': float(r['ga_pg']),
            'gd': int(r['gd']),
            'points_pg': float(r['points_pg']),
        }

    def get_standings(self, team: str, date: datetime = None, season_year: int = None, phase: str = None) -> Dict:
        """Posicion en la tabla, point-in-time.

        Con `date` + `season_year`: calcula la tabla acumulada SOLO con partidos
        FINISHED de esa temporada (y esa fase, si la liga tiene Apertura/Clausura)
        anteriores a `date` -- asi un partido de 2015 usa la tabla de 2015, no la
        tabla de la temporada actual. Sin esos argumentos (prediccion en vivo de
        un partido futuro, donde no hay "fuga" posible porque de verdad queremos
        el estado mas reciente conocido) usa la temporada de referencia completa,
        igual que antes.

        Sigue aceptando un solo `team` (contrato sin cambios, es la única forma
        pública) -- el ahorro de "una tabla por partido" vive en create_match_features(),
        que llama _get_standings_table()/_extract_team_standings() directamente en vez
        de pasar por acá dos veces.
        """
        table = self._get_standings_table(date=date, season_year=season_year, phase=phase)
        return self._extract_team_standings(table, team)

    def get_standings_table(self, date: datetime = None, season_year: int = None, phase: str = None) -> pd.DataFrame:
        """Tabla de posiciones completa (todos los equipos), point-in-time -- misma
        semántica que get_standings() pero sin reducir a un solo equipo. Pública
        para consumidores externos (ej. menú de Liga MX) que necesitan la tabla
        entera para mostrarla, no solo la fila de un equipo."""
        return self._get_standings_table(date=date, season_year=season_year, phase=phase)

    def get_rest_days(self, team: str, match_date: datetime) -> Dict:
        """Días de descanso"""
        all_matches = self._all_matches()
        
        team_matches = all_matches[
            ((all_matches['home_team'] == team) | (all_matches['away_team'] == team)) &
            (all_matches['status'] == 'FINISHED')
        ].sort_values('date', ascending=False)
        
        if len(team_matches) == 0:
            return {'rest_days': 7, 'matches_2_weeks': 0, 'fatigue': 0}
        
        last_match = team_matches[team_matches['date'] < match_date]
        
        if len(last_match) == 0:
            return {'rest_days': 14, 'matches_2_weeks': 0, 'fatigue': 0}
        
        last_match = last_match.iloc[0]
        rest_days = (match_date - last_match['date']).days
        # Equipo recien ascendido: su ultimo FINISHED en el dataset puede ser de
        # antes de que lo descendieran (300-450+ dias) -- no descanso real, un
        # hueco de datos. Sin tope, StandardScaler/el modelo lo trata como outlier
        # extremo (ver src/feature_engineering.py::calculate_rest_days, mismo bug,
        # encontrado con IPS @ SUN dando 99.998% de confianza).
        if rest_days > 30:
            rest_days = 7

        two_weeks_ago = match_date - timedelta(days=14)
        recent = team_matches[
            (team_matches['date'] >= two_weeks_ago) & 
            (team_matches['date'] < match_date)
        ]
        
        return {
            'rest_days': rest_days,
            'matches_2_weeks': len(recent),
            'fatigue': min(len(recent) / 2.0, 3.0),
        }
    
    def _build_elo_history(self) -> None:
        """Elo incremental, aislado a esta liga (mismo dataset que _all_matches()).

        A diferencia de core.elo.EloTracker (que solo guarda el rating final y
        alimenta el prior de Dixon-Coles), acá se guarda el historial completo
        por equipo -- (fecha, rating_despues_del_partido) -- porque
        create_training_dataset() necesita el Elo de cada equipo en la fecha de
        CADA partido histórico, no solo el rating actual. Duplicado intencional
        de la matemática de EloTracker en vez de importarla: core/ depende de
        src_v2, no al revés, así que src_v2 no puede importar de core/ sin
        invertir esa capa.
        """
        ratings: Dict[str, float] = {}
        dates_by_team: Dict[str, List] = {}
        ratings_by_team: Dict[str, List[float]] = {}

        finished = self._all_matches()
        finished = finished[finished['status'] == 'FINISHED'].sort_values('date')

        for _, m in finished.iterrows():
            home, away = m['home_team'], m['away_team']
            home_r = ratings.get(home, ELO_INITIAL_RATING)
            away_r = ratings.get(away, ELO_INITIAL_RATING)

            expected_home = 1.0 / (1.0 + 10 ** (-((home_r + ELO_HOME_ADVANTAGE) - away_r) / 400.0))
            if m['home_score'] > m['away_score']:
                actual_home = 1.0
            elif m['home_score'] < m['away_score']:
                actual_home = 0.0
            else:
                actual_home = 0.5

            new_home_r = home_r + ELO_K_FACTOR * (actual_home - expected_home)
            new_away_r = away_r + ELO_K_FACTOR * ((1.0 - actual_home) - (1.0 - expected_home))
            ratings[home] = new_home_r
            ratings[away] = new_away_r

            dates_by_team.setdefault(home, []).append(m['date'])
            ratings_by_team.setdefault(home, []).append(new_home_r)
            dates_by_team.setdefault(away, []).append(m['date'])
            ratings_by_team.setdefault(away, []).append(new_away_r)

        self._elo_dates_by_team = dates_by_team
        self._elo_ratings_by_team = ratings_by_team

    def get_elo(self, team: str, date: datetime) -> float:
        """Elo del equipo estrictamente antes de `date` (point-in-time, sin fuga)."""
        if not hasattr(self, '_elo_dates_by_team'):
            self._build_elo_history()

        team_dates = self._elo_dates_by_team.get(team)
        if not team_dates:
            return ELO_INITIAL_RATING

        idx = bisect.bisect_left(team_dates, date)
        if idx == 0:
            return ELO_INITIAL_RATING
        return self._elo_ratings_by_team[team][idx - 1]

    def _build_odds_lookup(self) -> None:
        self._odds_lookup: Dict[Tuple[str, str, pd.Timestamp], Tuple[float, float, float]] = {}
        odds_path = self.data_dir / "odds_premier_football_data_co_uk.csv"
        if not odds_path.exists():
            return
        odf = pd.read_csv(odds_path, parse_dates=['date'])
        for _, r in odf.iterrows():
            key = (r['home_team'], r['away_team'], pd.Timestamp(r['date']).normalize())
            self._odds_lookup[key] = (r['odds_home_prob'], r['odds_draw_prob'], r['odds_away_prob'])

    def get_odds(self, home: str, away: str, date: datetime) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Probabilidad implícita de mercado para este partido exacto. NO es point-in-time
        (ver __init__) -- la cuota es información pre-partido legítima. `(None, None, None)`
        si no hay cuotas cargadas para esta liga o no se encontró el partido (ej. fixture
        futuro todavía sin mercado abierto, o temporada sin cobertura en el CSV de origen)."""
        if not hasattr(self, '_odds_lookup'):
            self._build_odds_lookup()
        key = (home, away, pd.Timestamp(date).normalize())
        return self._odds_lookup.get(key, (None, None, None))

    def get_team_form_weighted(self, team: str, date: datetime, n_games: int = 5) -> float:
        """Puntos por partido de los últimos `n_games`, ponderados por el Elo del
        rival en el momento de cada partido -- "paridad": ganarle a un equipo
        fuerte pesa más que ganarle a uno débil, en vez de tratar todo W/D/L
        igual (que es lo único que hacía get_team_form hasta ahora)."""
        historical = self._all_matches()

        team_matches = historical[
            ((historical['home_team'] == team) | (historical['away_team'] == team)) &
            (historical['date'] < date) &
            (historical['status'] == 'FINISHED')
        ].sort_values('date', ascending=False).head(n_games)

        if team_matches.empty:
            return 0.0

        weighted_pts = 0.0
        total_weight = 0.0
        for _, m in team_matches.iterrows():
            is_home = m['home_team'] == team
            opponent = m['away_team'] if is_home else m['home_team']
            opp_elo = self.get_elo(opponent, m['date'])
            weight = opp_elo / ELO_INITIAL_RATING

            team_goals = m['home_score'] if is_home else m['away_score']
            opp_goals = m['away_score'] if is_home else m['home_score']
            pts = 3.0 if team_goals > opp_goals else (1.0 if team_goals == opp_goals else 0.0)

            weighted_pts += pts * weight
            total_weight += weight

        return weighted_pts / total_weight if total_weight else 0.0

    def create_match_features(self, home: str, away: str, date: datetime,
                               season_year: int = None, phase: str = None) -> Dict:
        """Crear todas las features para un partido.

        `season_year`/`phase` son opcionales: al entrenar (build_training_dataset)
        se pasan para que `get_standings` calcule la tabla point-in-time de la
        temporada/fase real del partido. En serving en vivo (prediccion de un
        partido futuro) se dejan en None a proposito -- ver docstring de
        get_standings.
        """
        # Get individual stats
        home_form = self.get_team_form_detailed(home, date)
        away_form = self.get_team_form_detailed(away, date)

        home_venue = self.get_venue_performance(home, 'home', date)
        away_venue = self.get_venue_performance(away, 'away', date)

        standings_table = self._get_standings_table(date=date, season_year=season_year, phase=phase)
        home_stand = self._extract_team_standings(standings_table, home)
        away_stand = self._extract_team_standings(standings_table, away)
        
        home_rest = self.get_rest_days(home, date)
        away_rest = self.get_rest_days(away, date)
        
        h2h = self.get_head_to_head(home, away, date)

        # Build feature dict
        features = {
            'home_team': home,
            'away_team': away,
            'date': date,
            
            # Standings differences
            'points_diff': home_stand['points'] - away_stand['points'],
            'gd_diff': home_stand['gd'] - away_stand['gd'],
            'position_diff': away_stand['position'] - home_stand['position'],
            'points_pg_diff': home_stand['points_pg'] - away_stand['points_pg'],
            
            # Form differences
            'form_points_diff': home_form['points'] - away_form['points'],
            'form_gd_diff': (home_form['goals_for'] - home_form['goals_against']) - (away_form['goals_for'] - away_form['goals_against']),
            'form_win_rate_diff': home_form['win_rate'] - away_form['win_rate'],
            
            # Home advantage
            'home_win_rate_home': home_venue['win_rate'],
            'away_win_rate_away': away_venue['win_rate'],
            'home_advantage_rate': home_venue['win_rate'] - away_venue['win_rate'],
            'home_points_pg_home': home_venue['points_per_game'],
            'away_points_pg_away': away_venue['points_per_game'],
            
            # Rest days
            'home_rest_days': home_rest['rest_days'],
            'away_rest_days': away_rest['rest_days'],
            'rest_diff': home_rest['rest_days'] - away_rest['rest_days'],
            'home_fatigue': home_rest['fatigue'],
            'away_fatigue': away_rest['fatigue'],
            
            # H2H
            'h2h_matches': h2h['matches'],
            'h2h_home_win_rate': h2h['home_wins'] / max(1, h2h['matches']),
            
            # Absolute values (for diversity)
            'home_position': home_stand['position'],
            'away_position': away_stand['position'],
            'home_win_rate': home_form['win_rate'],
            'away_win_rate': away_form['win_rate'],
            'home_gpg': home_form['goals_per_game'],
            'away_gpg': away_form['goals_per_game'],
            'home_gcpg': home_form['goals_conceded_per_game'],
            'away_gcpg': away_form['goals_conceded_per_game'],
            'home_unbeaten': home_form['unbeaten_streak'],
            'away_unbeaten': away_form['unbeaten_streak'],
            'home_clean_sheets': home_form['clean_sheets'],
            'away_clean_sheets': away_form['clean_sheets'],

            # Placeholder for home advantage (always 1 since we always predict home team)
            'is_home': 1,
        }

        # Extras opt-in por liga (ver __init__).
        if 'elo' in self.extra_features:
            home_elo = self.get_elo(home, date)
            away_elo = self.get_elo(away, date)
            features['home_elo'] = home_elo
            features['away_elo'] = away_elo
            features['elo_diff'] = home_elo - away_elo

        if 'odds' in self.extra_features:
            oh, od, oa = self.get_odds(home, away, date)
            # Sin cuotas para este partido: 1/3 cada uno (prior neutral), no 0 -- 0
            # implicaria "imposible", que es peor que no tener la señal.
            features['odds_home_prob'] = oh if oh is not None else 1 / 3
            features['odds_draw_prob'] = od if od is not None else 1 / 3
            features['odds_away_prob'] = oa if oa is not None else 1 / 3
        # Defensa: rellenar cualquier NaN restante con 0 (antes esto estaba
        # despues de un return y nunca se ejecutaba -- ver docs de la sesion).
        for k, v in features.items():
            if isinstance(v, float) and pd.isna(v):
                features[k] = 0.0
        return features

    def create_training_dataset(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Crear dataset para entrenamiento"""
        all_matches = pd.concat([
            df[df['status'] == 'FINISHED'].assign(_season_year=year)
            for year, df in self.matches_by_season.items()
        ])

        features_list = []
        targets = []

        for _, m in all_matches.iterrows():
            try:
                phase = m['phase'] if 'phase' in m.index and pd.notna(m['phase']) else None
                feats = self.create_match_features(m['home_team'], m['away_team'], m['date'],
                                                    season_year=int(m['_season_year']), phase=phase)

                # Target: 0=away, 1=draw, 2=home
                if m['home_score'] > m['away_score']:
                    target = 2
                elif m['home_score'] < m['away_score']:
                    target = 0
                else:
                    target = 1
                
                # Remove non-numeric
                numeric_feats = {k: v for k, v in feats.items() 
                              if k not in ['home_team', 'away_team', 'date']}
                features_list.append(numeric_feats)
                targets.append(target)
                
            except Exception as e:
                continue
        
        print(f"✅ Dataset: {len(features_list)} samples, {len(features_list[0]) if features_list else 0} features")
        
        return pd.DataFrame(features_list), pd.Series(targets, name='result')
    
    def _default_form(self) -> Dict:
        """Default form values"""
        return {
            'wins': 0, 'draws': 0, 'losses': 0,
            'goals_for': 0, 'goals_against': 0, 'points': 0,
            'goal_difference': 0, 'goal_difference_per_game': 0.0,
            'win_rate': 0.0, 'points_per_game': 0.0,
            'goals_per_game': 0.0, 'goals_conceded_per_game': 0.0,
            'unbeaten_streak': 0, 'clean_sheets': 0,
        }
    
    def _default_venue(self, venue: str) -> Dict:
        """Default venue performance"""
        return {
            'matches_played': 0, 'wins': 0, 'draws': 0, 'losses': 0,
            'goals_for': 0, 'goals_against': 0, 'points': 0,
            'goal_difference': 0, 'goal_difference_per_game': 0.0,
            'win_rate': 0.0, 'goals_per_game': 0.0, 'goals_conceded_per_game': 0.0,
            'points_per_game': 0.0, 'clean_sheets_rate': 0.0, 'scoring_rate': 0.0,
        }
    
    def _default_standings(self) -> Dict:
        """Default standings"""
        return {
            'position': 20, 'points': 0, 'played': 0,
            'win_rate': 0.0, 'goals_for_pg': 0.0, 'goals_against_pg': 0.0,
            'gd': 0, 'points_pg': 0.0,
        }


def get_feature_engineer(data_dir: str = "data/cleaned") -> FeatureEngineer:
    """Factory function"""
    return FeatureEngineer(data_dir)
