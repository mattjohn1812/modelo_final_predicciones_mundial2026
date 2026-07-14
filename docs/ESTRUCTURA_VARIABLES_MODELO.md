# Estructura de variables del modelo

El dataset de cuartos conserva la estructura del dataset histórico de entrenamiento para asegurar compatibilidad con el modelo.

## Variables de identificación

- `match_number`: número del partido dentro del fixture de cuartos.
- `date`: fecha del partido.
- `kickoff_utc`: hora de inicio en UTC.
- `stage`: fase del torneo; en este caso, `quarterfinal`.
- `home_team`: primer equipo del cruce.
- `away_team`: segundo equipo del cruce.
- `stadium`, `host_city`, `host_country`: información de sede.

## Variables de fuerza deportiva

- `home_elo_rating`, `away_elo_rating`: rating ELO aproximado.
- `elo_diff`: diferencia ELO entre equipos.
- `home_fifa_rank`, `away_fifa_rank`: ranking FIFA.
- `fifa_rank_diff`: diferencia de ranking.
- `home_fifa_total_points`, `away_fifa_total_points`: puntos FIFA.
- `fifa_points_diff`: diferencia de puntos FIFA.

## Variables de forma reciente

- `form_points_5_diff`: diferencia de puntos de forma reciente.
- `goals_for_5_diff`: diferencia de goles a favor recientes.
- `goals_against_5_diff`: diferencia de goles recibidos recientes.
- `win_rate_5_diff`: diferencia de tasa de victoria reciente.

## Variables de contexto

- `neutral`: indica si el partido se juega en campo neutral.
- `home_is_host`, `away_is_host`: indica si algún equipo es anfitrión.
- `tournament_importance`: pondera la importancia de la fase.
- `days_since_last_match_diff`: diferencia de descanso entre equipos.

## Variable objetivo en entrenamiento

- `home_score`: goles del primer equipo.
- `away_score`: goles del segundo equipo.
- `result`: resultado categórico (`home_win`, `draw`, `away_win`).
