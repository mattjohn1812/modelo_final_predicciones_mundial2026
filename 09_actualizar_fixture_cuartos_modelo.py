from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
cuartos = DATA / "dataset_cuartos_2026_para_predecir.csv"
salida = DATA / "fixtures_cuartos_modelo.csv"

if not cuartos.exists():
    raise FileNotFoundError("No se encontró data/dataset_cuartos_2026_para_predecir.csv")

df = pd.read_csv(cuartos)
if len(df) != 4:
    raise ValueError("El fixture de cuartos debe contener exactamente 4 partidos.")
if set(df["stage"].astype(str)) != {"quarterfinal"}:
    raise ValueError("La columna stage debe contener únicamente quarterfinal.")

df.to_csv(salida, index=False)
print("Fixture de cuartos actualizado:", salida)
print(df[["match_number", "date", "home_team", "away_team", "stadium"]])
