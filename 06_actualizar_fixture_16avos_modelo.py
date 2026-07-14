from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
entrada = DATA / "dataset_16avos_2026_para_predecir.csv"
salida = DATA / "fixtures_16avos_modelo.csv"

if not entrada.exists():
    raise FileNotFoundError("No se encontró data/dataset_16avos_2026_para_predecir.csv")

df = pd.read_csv(entrada)
if len(df) != 16:
    raise ValueError("El fixture de 16avos/ronda de 32 debe contener exactamente 16 partidos.")
if set(df["stage"].astype(str)) != {"round-of-32"}:
    raise ValueError("La columna stage debe contener únicamente round-of-32.")

df.to_csv(salida, index=False)
print("Fixture de 16avos/ronda de 32 actualizado:", salida)
print(df[["match_number", "date", "home_team", "away_team", "official_winner"]])
