# Fundamento matemático del modelo

## 1. Regresión de Poisson

El número de goles de una selección se modela como una variable de conteo. Por ello se utiliza una regresión de Poisson para estimar el valor esperado de goles.

La ecuación del modelo es:

```text
log(lambda_i) = beta_0 + beta_1 x_i1 + beta_2 x_i2 + ... + beta_p x_ip
```

Equivalente a:

```text
lambda_i = exp(beta_0 + beta_1 x_i1 + beta_2 x_i2 + ... + beta_p x_ip)
```

Donde `lambda_i` representa los goles esperados para un equipo en un partido.

## 2. Distribución de Poisson

La probabilidad de que un equipo anote `k` goles se calcula mediante:

```text
P(X = k) = (e^(-lambda) * lambda^k) / k!
```

En cada partido se obtienen dos tasas esperadas:

```text
lambda_home = goles esperados del primer equipo
lambda_away = goles esperados del segundo equipo
```

## 3. Probabilidad conjunta del marcador

La probabilidad de un marcador específico se calcula como el producto de ambas probabilidades marginales:

```text
P(marcador = x-y) = P(Home = x) * P(Away = y)
```

El marcador estimado corresponde al marcador con mayor probabilidad conjunta.

## 4. Probabilidades de resultado

Las probabilidades de victoria, empate y derrota se calculan sumando combinaciones de marcadores posibles:

```text
P(gana local) = suma P(x-y), para todo x > y
P(empate) = suma P(x-y), para todo x = y
P(gana visitante) = suma P(x-y), para todo x < y
```

## 5. Monte Carlo

El modelo realiza 10 000 simulaciones por partido. En cada simulación se generan goles aleatorios bajo distribución de Poisson:

```text
Goles_home ~ Poisson(lambda_home)
Goles_away ~ Poisson(lambda_away)
```

Con los escenarios simulados se estiman probabilidades empíricas de victoria, empate y derrota.

## 6. Clasificación en fase eliminatoria

En cuartos de final no puede existir empate definitivo. Si el partido termina empatado en 90 minutos, el clasificado se define en suplementario o penales. Por ello se utiliza:

```text
P(clasifica local) = P(gana local) + P(empate) / 2
P(clasifica visitante) = P(gana visitante) + P(empate) / 2
```

El equipo con mayor probabilidad de clasificación es seleccionado como semifinalista estimado.
