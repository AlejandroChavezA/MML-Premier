"""Descarga cuotas históricas 1X2 de football-data.co.uk para Premier League (división E0)
y las normaliza a los nombres de equipo que usa el resto del pipeline (football-data.org).

football-data.co.uk es un sitio PÚBLICO Y DISTINTO de football-data.org (el que ya usa
update_premier_data.py / src/data_collection.py) -- un CSV gratis por temporada, sin scraping
ni API key, actualizado varias veces por semana. Dos features nuevas que no existían en este
repo hasta ahora:

- Probabilidad implícita de mercado (cuota promedio de ~10 casas de apuestas, columnas
  AvgH/AvgD/AvgA), normalizada para quitar el margen de la casa (overround). Es, en la
  literatura de predicción de fútbol, típicamente la señal individual más fuerte para 1X2 --
  incorpora lesiones/rumores/forma que ningún feature derivado de resultados puede capturar.
- xG real por partido (columnas HxG/AxG) -- solo presente desde la temporada en curso en este
  sitio, no en temporadas anteriores (quedan NaN ahí, no es un bug).

Ver experiments/premier_outcome_leaderboard.jsonl (fases 1-5, 2026-11) para el contexto: sin
estas dos señales, el techo medido con datos point-in-time + modelos ya construidos fue 49.2%
(producción); esto es lo que se intenta romper.

Uso:
    python -m src.build_premier_odds_dataset

Salida:
- data/raw/odds/football_data_co_uk/e0_{season}.csv  (una por temporada, tal cual se descarga)
- data/cleaned/odds_premier_football_data_co_uk.csv  (combinado, normalizado, joinable por
  date+home_team+away_team contra data/cleaned/matches_{season}_cleaned.csv)
"""
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "odds" / "football_data_co_uk"
CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned" / "odds_premier_football_data_co_uk.csv"

BASE_URL = "https://www.football-data.co.uk/mmz4281"
DIVISION = "E0"
SEASONS = [2023, 2024, 2025, 2026]  # mismas temporadas que data/cleaned/matches_{season}_cleaned.csv

# Nuestro nombre (football-data.org, ver data/cleaned/matches_*.csv) -> nombre corto de
# football-data.co.uk. Verificado equipo por equipo contra los CSV reales de las 4 temporadas
# de SEASONS (ver sesión que agregó este script) -- no es una tabla genérica copiada de otro
# lado, cubre exactamente los 27 equipos que aparecieron en Premier 2023-24..2026-27.
TEAM_ALIASES = {
    "AFC Bournemouth": "Bournemouth",
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton",
    "Burnley FC": "Burnley",
    "Chelsea FC": "Chelsea",
    "Coventry City FC": "Coventry",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Hull City AFC": "Hull",
    "Ipswich Town FC": "Ipswich",
    "Leeds United FC": "Leeds",
    "Leicester City FC": "Leicester",
    "Liverpool FC": "Liverpool",
    "Luton Town FC": "Luton",
    "Manchester City FC": "Man City",
    "Manchester United FC": "Man United",
    "Newcastle United FC": "Newcastle",
    "Nottingham Forest FC": "Nott'm Forest",
    "Sheffield United FC": "Sheffield United",
    "Southampton FC": "Southampton",
    "Sunderland AFC": "Sunderland",
    "Tottenham Hotspur FC": "Tottenham",
    "West Ham United FC": "West Ham",
    "Wolverhampton Wanderers FC": "Wolves",
}
_REVERSE_ALIASES = {short: ours for ours, short in TEAM_ALIASES.items()}


def _season_code(season: int) -> str:
    """2023 -> '2324' (temporada 2023-24) -- mismo formato que usa la URL del sitio."""
    return f"{str(season)[2:]}{str(season + 1)[2:]}"


def _download_season(season: int) -> pd.DataFrame:
    url = f"{BASE_URL}/{_season_code(season)}/{DIVISION}.csv"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"e0_{season}.csv"
    raw_path.write_bytes(resp.content)

    df = pd.read_csv(raw_path)
    df["_season_year"] = season
    return df


def _implied_probs(row: pd.Series) -> pd.Series:
    """Probabilidad implícita del mercado desde la cuota promedio (AvgH/AvgD/AvgA),
    normalizada para quitar el margen de la casa -- las 3 cuotas siempre dan una suma de
    probabilidades "en crudo" > 1 (el overround), hay que repartir ese exceso."""
    h, d, a = row.get("AvgH"), row.get("AvgD"), row.get("AvgA")
    if pd.isna(h) or pd.isna(d) or pd.isna(a) or h <= 0 or d <= 0 or a <= 0:
        return pd.Series({"odds_home_prob": None, "odds_draw_prob": None, "odds_away_prob": None})
    raw_h, raw_d, raw_a = 1.0 / h, 1.0 / d, 1.0 / a
    total = raw_h + raw_d + raw_a
    return pd.Series({
        "odds_home_prob": raw_h / total,
        "odds_draw_prob": raw_d / total,
        "odds_away_prob": raw_a / total,
    })


def build(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    frames = [_download_season(s) for s in seasons]
    raw = pd.concat(frames, ignore_index=True)

    unmapped = (set(raw["HomeTeam"].unique()) | set(raw["AwayTeam"].unique())) - set(_REVERSE_ALIASES)
    if unmapped:
        raise ValueError(
            f"Equipos sin alias en TEAM_ALIASES: {sorted(unmapped)} -- agregalos antes de "
            "seguir (si no, esos partidos se pierden silenciosamente en el join por fecha+equipo)."
        )

    out = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"], format="%d/%m/%Y"),
        "home_team": raw["HomeTeam"].map(_REVERSE_ALIASES),
        "away_team": raw["AwayTeam"].map(_REVERSE_ALIASES),
        "season_year": raw["_season_year"],
    })
    out = pd.concat([out, raw.apply(_implied_probs, axis=1)], axis=1)
    out["odds_avg_home"] = raw.get("AvgH")
    out["odds_avg_draw"] = raw.get("AvgD")
    out["odds_avg_away"] = raw.get("AvgA")
    if "HxG" in raw.columns:
        out["xg_home"] = raw["HxG"]
        out["xg_away"] = raw["AxG"]

    CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CLEANED_PATH, index=False)

    n_with_odds = out["odds_home_prob"].notna().sum()
    n_with_xg = out["xg_home"].notna().sum() if "xg_home" in out.columns else 0
    print(f"Guardado {len(out)} partidos en {CLEANED_PATH}")
    print(f"  Con odds válidas: {n_with_odds}/{len(out)}")
    print(f"  Con xG real:      {n_with_xg}/{len(out)}")
    return out


if __name__ == "__main__":
    build()
