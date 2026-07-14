from pathlib import Path
import shutil
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)

train = DATA / "dataset_modelo_train_ready_1993.csv"
r32 = DATA / "dataset_16avos_2026_para_predecir.csv"
octavos = DATA / "dataset_octavos_2026_para_predecir.csv"
cuartos = DATA / "dataset_cuartos_2026_para_predecir.csv"

for archivo in [train, r32, octavos, cuartos]:
    if not archivo.exists():
        raise FileNotFoundError(f"No se encontró {archivo}")

shutil.copy(train, DATA / "data_modelo.csv")
shutil.copy(r32, DATA / "fixtures_16avos_modelo.csv")
shutil.copy(octavos, DATA / "fixtures_octavos_modelo.csv")
shutil.copy(cuartos, DATA / "fixtures_cuartos_modelo.csv")

print("Dataset de entrenamiento preparado:", DATA / "data_modelo.csv")
print("Fixture de 16avos preparado:", DATA / "fixtures_16avos_modelo.csv", "filas:", len(pd.read_csv(r32)))
print("Fixture de octavos preparado:", DATA / "fixtures_octavos_modelo.csv", "filas:", len(pd.read_csv(octavos)))
print("Fixture de cuartos preparado:", DATA / "fixtures_cuartos_modelo.csv", "filas:", len(pd.read_csv(cuartos)))
