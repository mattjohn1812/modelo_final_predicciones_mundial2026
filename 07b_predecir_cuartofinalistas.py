from pathlib import Path
from utils_modelo import preparar_dataset_entrenamiento, entrenar_modelos, cargar_modelos, guardar_modelos, predecir_octavos

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
TRAIN_CSV = DATA / "dataset_modelo_train_ready_1993.csv"
OCTAVOS_CSV = DATA / "dataset_octavos_2026_para_predecir.csv"

try:
    modelos = cargar_modelos(MODELS)
except Exception:
    df_train = preparar_dataset_entrenamiento(TRAIN_CSV)
    modelos, metricas = entrenar_modelos(df_train)
    guardar_modelos(modelos, MODELS)
    metricas.to_csv(OUTPUTS / "resumen_metricas_modelos.csv", index=False)

pred, cuartofinalistas, top10 = predecir_octavos(modelos, OCTAVOS_CSV, n_simulaciones=10000)
pred.to_csv(OUTPUTS / "prediccion_octavos_a_cuartos.csv", index=False)
pred.to_csv(OUTPUTS / "predicciones_octavos_mundial_2026.csv", index=False)
cuartofinalistas.to_csv(OUTPUTS / "clasificados_cuartos_mundial_2026.csv", index=False)
top10.to_csv(OUTPUTS / "top10_marcadores_octavos.csv", index=False)
print("Predicción de octavos generada correctamente.")
print(pred[["home_team", "away_team", "marcador_estimado", "candidato_cuartos"]])
