# Modelo predictivo de fases eliminatorias - Mundial FIFA 2026

Repositorio académico para estimar resultados de la fase eliminatoria del Mundial FIFA 2026 usando aprendizaje supervisado. El trabajo integra **16avos o ronda de 32**, **octavos de final**, **cuartos de final** y una proyección hacia **semifinales y finalistas**.

## Integrantes

- Santillan Valle Jhon Kelvin
- Salazar Salazar Luis Grimaldo

## Problema de estudio

El problema consiste en estimar, a partir de información histórica y variables deportivas, el marcador probable de partidos de eliminación directa y el equipo con mayor probabilidad de avanzar a la siguiente fase. Para ello se utilizan modelos de conteo de goles y simulaciones probabilísticas.

## Objetivo general

Construir un modelo predictivo que estime marcadores, probabilidades de resultado y probabilidades de clasificación en las fases eliminatorias del Mundial FIFA 2026.

## Flujo metodológico

```text
Data histórica de entrenamiento
        ↓
Regresión de Poisson para goles esperados
        ↓
Distribución de Poisson para marcadores
        ↓
Simulación Monte Carlo
        ↓
Probabilidades de victoria, empate y clasificación
        ↓
16avos → Octavos → Cuartos → Semifinales → Finalistas
```

## Data utilizada

| Archivo | Uso dentro del proyecto |
|---|---|
| `data/dataset_modelo_train_ready_1993.csv` | Base histórica para entrenamiento supervisado |
| `data/dataset_16avos_2026_para_predecir.csv` | Fixture de ronda de 32 o 16avos para predicción |
| `data/dataset_octavos_2026_para_predecir.csv` | Fixture de octavos para predicción |
| `data/dataset_cuartos_2026_para_predecir.csv` | Fixture de cuartos para predicción |
| `data/dataset_semifinales_estimado_para_predecir.csv` | Fixture estimado de semifinales generado a partir de cuartos |

La data de entrenamiento se usa para ajustar el modelo. Los fixtures de fases eliminatorias no entrenan el modelo; solo representan escenarios de predicción.

## Modelo matemático

El modelo principal utiliza regresión de Poisson porque los goles son una variable de conteo. Para cada partido se estiman dos tasas esperadas:

```text
lambda_home = goles esperados del equipo local
lambda_away = goles esperados del equipo visitante
```

La ecuación de la distribución de Poisson es:

```text
P(X = k) = (e^(-lambda) * lambda^k) / k!
```

La regresión de Poisson se expresa como:

```text
log(lambda_i) = beta_0 + beta_1*x_i1 + beta_2*x_i2 + ... + beta_p*x_ip
```

Por tanto:

```text
lambda_i = exp(beta_0 + beta_1*x_i1 + beta_2*x_i2 + ... + beta_p*x_ip)
```

La probabilidad conjunta de un marcador se calcula como:

```text
P(score_home = h, score_away = a) = P_home(h) * P_away(a)
```

En eliminación directa, el empate en 90 minutos no es resultado final. Por ello se calcula:

```text
P(clasifica_home) = P(home_win) + P(draw) / 2
P(clasifica_away) = P(away_win) + P(draw) / 2
```

Además, se ejecutan 10 000 simulaciones Monte Carlo por partido para estimar probabilidades empíricas de victoria, empate y clasificación.

## Métricas del modelo

| modelo                          | variable   |     MAE |    RMSE |   Accuracy |   F1_macro |   LogLoss |
|:--------------------------------|:-----------|--------:|--------:|-----------:|-----------:|----------:|
| Poisson home_score              | home_score |   1.012 |   1.32  |    nan     |    nan     |   nan     |
| Poisson away_score              | away_score |   0.82  |   1.086 |    nan     |    nan     |   nan     |
| Resultado derivado de Poisson   | result     | nan     | nan     |      0.598 |      0.441 |     0.871 |
| Regresión logística multinomial | result     | nan     | nan     |      0.573 |      0.52  |     0.888 |

## Resultados de 16avos / ronda de 32

La siguiente tabla muestra los goles esperados, marcador estimado, probabilidades de resultado y candidato a clasificar a octavos.

|   match_number | home_team     | away_team              |   lambda_home |   lambda_away | marcador_estimado   |   prob_marcador |   prob_home_win |   prob_draw |   prob_away_win |   prob_clasifica_home |   prob_clasifica_away | candidato_octavos   |
|---------------:|:--------------|:-----------------------|--------------:|--------------:|:--------------------|----------------:|----------------:|------------:|----------------:|----------------------:|----------------------:|:--------------------|
|              1 | South Africa  | Canada                 |         0.781 |         1.709 | 0 - 1               |           14.16 |           17.08 |       23.38 |           59.54 |                 28.77 |                 71.23 | Canada              |
|              2 | Brazil        | Japan                  |         1.435 |         1.062 | 1 - 1               |           12.55 |           46.88 |       26.04 |           27.08 |                 59.9  |                 40.1  | Brazil              |
|              3 | Germany       | Paraguay               |         1.604 |         1.044 | 1 - 1               |           11.86 |           50.3  |       24.82 |           24.88 |                 62.71 |                 37.29 | Germany             |
|              4 | Netherlands   | Morocco                |         1.457 |         1.042 | 1 - 1               |           12.48 |           47.24 |       26.41 |           26.35 |                 60.44 |                 39.55 | Netherlands         |
|              5 | Ivory Coast   | Norway                 |         0.858 |         1.726 | 0 - 1               |           13.03 |           18.51 |       22.71 |           58.78 |                 29.86 |                 70.14 | Norway              |
|              6 | France        | Sweden                 |         2.444 |         0.738 | 2 - 0               |           12.39 |           74.87 |       15.99 |            9.14 |                 82.86 |                 17.14 | France              |
|              7 | Mexico        | Ecuador                |         1.184 |         1.072 | 1 - 1               |           13.3  |           38.87 |       28.1  |           33.03 |                 52.92 |                 47.08 | Mexico              |
|              8 | England       | DR Congo               |         2.138 |         0.601 | 2 - 0               |           14.78 |           73.04 |       17.89 |            9.07 |                 81.99 |                 18.02 | England             |
|              9 | Belgium       | Senegal                |         1.487 |         1.043 | 1 - 1               |           12.36 |           48.02 |       25.38 |           26.6  |                 60.71 |                 39.29 | Belgium             |
|             10 | United States | Bosnia and Herzegovina |         1.738 |         0.827 | 1 - 0               |           13.36 |           58.83 |       23.42 |           17.75 |                 70.54 |                 29.46 | United States       |
|             11 | Spain         | Austria                |         1.865 |         0.751 | 1 - 0               |           13.63 |           64.15 |       21.3  |           14.55 |                 74.8  |                 25.2  | Spain               |
|             12 | Portugal      | Croatia                |         1.527 |         1.025 | 1 - 1               |           12.2  |           48.53 |       25.5  |           25.97 |                 61.28 |                 38.72 | Portugal            |
|             13 | Switzerland   | Algeria                |         1.55  |         0.99  | 1 - 0               |           12.22 |           50.87 |       25.15 |           23.98 |                 63.45 |                 36.56 | Switzerland         |
|             14 | Australia     | Egypt                  |         1.569 |         0.867 | 1 - 0               |           13.74 |           54.33 |       25.43 |           20.24 |                 67.05 |                 32.95 | Australia           |
|             15 | Argentina     | Cape Verde             |         2.96  |         0.486 | 2 - 0               |           13.97 |           86.64 |        9.75 |            3.61 |                 91.51 |                  8.49 | Argentina           |
|             16 | Colombia      | Ghana                  |         2.805 |         0.552 | 2 - 0               |           13.71 |           84.55 |       11.02 |            4.43 |                 90.06 |                  9.94 | Colombia            |

### Comparación referencial con ganador oficial de 16avos

El ganador oficial se conserva solo como referencia documental del fixture; no se usa como variable del modelo.

|   match_number | home_team     | away_team              | marcador_estimado   | candidato_octavos   | official_score   | official_winner   |
|---------------:|:--------------|:-----------------------|:--------------------|:--------------------|:-----------------|:------------------|
|              1 | South Africa  | Canada                 | 0 - 1               | Canada              | 0 - 1            | Canada            |
|              2 | Brazil        | Japan                  | 1 - 1               | Brazil              | 2 - 1            | Brazil            |
|              3 | Germany       | Paraguay               | 1 - 1               | Germany             | 1 - 1 (3-4 pens) | Paraguay          |
|              4 | Netherlands   | Morocco                | 1 - 1               | Netherlands         | 1 - 1 (2-3 pens) | Morocco           |
|              5 | Ivory Coast   | Norway                 | 0 - 1               | Norway              | 1 - 2            | Norway            |
|              6 | France        | Sweden                 | 2 - 0               | France              | 3 - 0            | France            |
|              7 | Mexico        | Ecuador                | 1 - 1               | Mexico              | 2 - 0            | Mexico            |
|              8 | England       | DR Congo               | 2 - 0               | England             | 2 - 1            | England           |
|              9 | Belgium       | Senegal                | 1 - 1               | Belgium             | 3 - 2            | Belgium           |
|             10 | United States | Bosnia and Herzegovina | 1 - 0               | United States       | 2 - 0            | United States     |
|             11 | Spain         | Austria                | 1 - 0               | Spain               | 3 - 0            | Spain             |
|             12 | Portugal      | Croatia                | 1 - 1               | Portugal            | 2 - 1            | Portugal          |
|             13 | Switzerland   | Algeria                | 1 - 0               | Switzerland         | 2 - 0            | Switzerland       |
|             14 | Australia     | Egypt                  | 1 - 0               | Australia           | 1 - 1 (2-4 pens) | Egypt             |
|             15 | Argentina     | Cape Verde             | 2 - 0               | Argentina           | 3 - 2            | Argentina         |
|             16 | Colombia      | Ghana                  | 2 - 0               | Colombia            | 1 - 0            | Colombia          |

## Resultados de octavos de final

|   match_number | home_team     | away_team   |   lambda_home |   lambda_away | marcador_estimado   |   prob_marcador |   prob_home_win |   prob_draw |   prob_away_win |   prob_clasifica_home |   prob_clasifica_away | candidato_cuartos   |
|---------------:|:--------------|:------------|--------------:|--------------:|:--------------------|----------------:|----------------:|------------:|----------------:|----------------------:|----------------------:|:--------------------|
|              1 | Canada        | Morocco     |         1.186 |         1.226 | 1 - 1               |           13.03 |           35.55 |       26.81 |           37.64 |                 48.95 |                 51.05 | Morocco             |
|              2 | Paraguay      | France      |         0.999 |         1.673 | 0 - 1               |           11.57 |           23.28 |       24.85 |           51.87 |                 35.7  |                 64.3  | France              |
|              3 | Brazil        | Norway      |         1.444 |         1.117 | 1 - 1               |           12.46 |           44.45 |       26.23 |           29.32 |                 57.56 |                 42.44 | Brazil              |
|              4 | Mexico        | England     |         1.146 |         1.118 | 1 - 1               |           13.32 |           37.01 |       28.48 |           34.51 |                 51.25 |                 48.75 | Mexico              |
|              5 | Portugal      | Spain       |         0.965 |         1.367 | 0 - 1               |           13.27 |           26.43 |       27.03 |           46.54 |                 39.95 |                 60.05 | Spain               |
|              6 | United States | Belgium     |         1.221 |         1.333 | 1 - 1               |           12.66 |           34.56 |       26.87 |           38.57 |                 47.99 |                 52.01 | Belgium             |
|              7 | Argentina     | Egypt       |         2.528 |         0.53  | 2 - 0               |           15.01 |           80.65 |       13.28 |            6.07 |                 87.29 |                 12.71 | Argentina           |
|              8 | Switzerland   | Colombia    |         1.191 |         1.392 | 1 - 1               |           12.53 |           31.64 |       27.4  |           40.96 |                 45.34 |                 54.66 | Colombia            |

## Resultados de cuartos de final

|   match_number | home_team   | away_team   |   lambda_home |   lambda_away | marcador_estimado   |   prob_marcador |   prob_home_win |   prob_draw |   prob_away_win |   prob_clasifica_home |   prob_clasifica_away | candidato_semifinales   |
|---------------:|:------------|:------------|--------------:|--------------:|:--------------------|----------------:|----------------:|------------:|----------------:|----------------------:|----------------------:|:------------------------|
|              1 | France      | Morocco     |         1.674 |         0.925 | 1 - 0               |           12.45 |           54.58 |       24.37 |           21.05 |                 66.77 |                 33.23 | France                  |
|              2 | Spain       | Belgium     |         1.816 |         0.812 | 1 - 0               |           13.12 |           62.34 |       21.74 |           15.92 |                 73.21 |                 26.79 | Spain                   |
|              3 | Norway      | England     |         1.141 |         1.373 | 1 - 1               |           12.68 |           30.57 |       26.95 |           42.48 |                 44.05 |                 55.95 | England                 |
|              4 | Argentina   | Switzerland |         1.797 |         0.825 | 1 - 0               |           13.05 |           60.38 |       22.47 |           17.15 |                 71.62 |                 28.39 | Argentina               |

## Proyección de semifinales y finalistas

|   match_number | home_team   | away_team   |   lambda_home |   lambda_away | marcador_estimado   |   prob_home_win |   prob_draw |   prob_away_win |   prob_clasifica_home |   prob_clasifica_away | candidato_final   |
|---------------:|:------------|:------------|--------------:|--------------:|:--------------------|----------------:|------------:|----------------:|----------------------:|----------------------:|:------------------|
|              1 | France      | Spain       |         1.107 |         1.277 | 1 - 1               |           31.48 |       28.05 |           40.47 |                 45.51 |                 54.5  | Spain             |
|              2 | England     | Argentina   |         1.19  |         1.399 | 1 - 1               |           32.22 |       26.8  |           40.98 |                 45.62 |                 54.38 | Argentina         |

### Finalistas estimados

|   match_number | home_team   | away_team   |   prob_clasifica_home |   prob_clasifica_away | finalista_estimado   |
|---------------:|:------------|:------------|----------------------:|----------------------:|:---------------------|
|              1 | France      | Spain       |                 45.51 |                 54.5  | Spain                |
|              2 | England     | Argentina   |                 45.62 |                 54.38 | Argentina            |

## Archivos principales de salida

| Archivo | Descripción |
|---|---|
| `outputs/prediccion_16avos_a_octavos.csv` | Predicción completa de ronda de 32 |
| `outputs/clasificados_octavos_mundial_2026.csv` | Clasificados estimados a octavos |
| `outputs/prediccion_octavos_a_cuartos.csv` | Predicción completa de octavos |
| `outputs/clasificados_cuartos_mundial_2026.csv` | Clasificados estimados a cuartos |
| `outputs/prediccion_cuartos_a_semifinales.csv` | Predicción completa de cuartos |
| `outputs/semifinalistas_estimados_mundial_2026.csv` | Semifinalistas estimados |
| `outputs/prediccion_semifinales_a_final.csv` | Proyección de semifinales |
| `outputs/finalistas_estimados_mundial_2026.csv` | Finalistas estimados |
| `outputs/top10_marcadores_16avos.csv` | Marcadores más probables de 16avos |
| `outputs/top10_marcadores_octavos.csv` | Marcadores más probables de octavos |
| `outputs/top10_marcadores_cuartos.csv` | Marcadores más probables de cuartos |

## Ejecución del proyecto

```bash
pip install -r requirements.txt
python 01_construir_data_modelo.py
python 02_entrenar_predecir_modelos.py
python 06_actualizar_fixture_16avos_modelo.py
python 07_predecir_octavistas.py
python 07b_predecir_cuartofinalistas.py
python 09_actualizar_fixture_cuartos_modelo.py
python 08_predecir_semifinalistas.py
python 11_proyectar_finalistas.py
python 10_ver_metricas_modelos.py
```

## Fuentes consultadas

- FIFA. Copa Mundial de la FIFA 2026.
- FIFA. Cobertura de la ronda de 32 del Mundial 2026.
- ESPN. Fixture, resultados y calendario del Mundial 2026.
- Sky Sports. Bracket y fixtures de fase eliminatoria del Mundial 2026.
- Maher, M. J. (1982). Modelling association football scores. *Statistica Neerlandica*.
- Dixon, M. J., & Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *Applied Statistics*.

## Limitaciones

El modelo usa variables estructuradas de rendimiento, ranking, forma reciente y goles. No incorpora lesiones, rotaciones confirmadas, sanciones, condiciones climáticas ni información táctica detallada. Por ello, los resultados deben interpretarse como estimaciones probabilísticas y no como certezas.
