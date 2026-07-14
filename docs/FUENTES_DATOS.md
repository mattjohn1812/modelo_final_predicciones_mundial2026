# Fuentes y criterios de construcción de los fixtures

Los fixtures de fases eliminatorias se organizaron a partir de los cruces disponibles del Mundial FIFA 2026 y se usaron únicamente como insumo de predicción.

## Fuentes principales

- FIFA. Copa Mundial de la FIFA 2026: torneo de 48 selecciones, calendario y estructura general. https://www.fifa.com/es/tournaments/mens/worldcup/canadamexicousa2026
- FIFA. Cobertura de la ronda de 32 del Mundial 2026. https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026/articles/matchday-23-preview-round-of-32
- ESPN. Fixture, resultados y bracket del Mundial 2026. https://www.espn.com/soccer/story/_/id/48939282/2026-fifa-world-cup-fixtures-results-match-schedule-group-stage-knockout-rounds-bracket
- Sky Sports. Bracket y fixtures de fases eliminatorias del Mundial 2026. https://www.skysports.com/football/news/32461/13556636/world-cup-2026-bracket-and-knockout-fixtures-whos-facing-who-in-the-last-16-and-route-to-final

## Criterio metodológico

La data histórica `dataset_modelo_train_ready_1993.csv` se mantiene como base de aprendizaje supervisado. Los archivos de fixture de 16avos, octavos y cuartos no se usan para entrenar el modelo; se usan solo como escenarios de predicción.

El resultado oficial de la ronda de 32 se conserva en columnas de referencia (`official_score`, `official_winner`) para trazabilidad, pero no se utiliza como variable predictora.
