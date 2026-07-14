from pathlib import Path
from utils_modelo import preparar_dataset_entrenamiento, entrenar_modelos, guardar_modelos

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

train_csv = DATA / "dataset_modelo_train_ready_1993.csv"
df_train = preparar_dataset_entrenamiento(train_csv)
modelos, metricas = entrenar_modelos(df_train)
guardar_modelos(modelos, MODELS)
metricas.to_csv(OUTPUTS / "resumen_metricas_modelos.csv", index=False)
metricas.to_csv(OUTPUTS / "competencia_modelos.csv", index=False)

print("Modelos entrenados y guardados en:", MODELS)
print(metricas)
