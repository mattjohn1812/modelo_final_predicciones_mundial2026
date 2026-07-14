from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils_modelo import preparar_dataset_entrenamiento, entrenar_modelos, cargar_modelos, guardar_modelos, predecir_cuartos

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

TRAIN_CSV = DATA / "dataset_modelo_train_ready_1993.csv"
CUARTOS_CSV = DATA / "dataset_cuartos_2026_para_predecir.csv"

try:
    modelos = cargar_modelos(MODELS)
except Exception:
    df_train = preparar_dataset_entrenamiento(TRAIN_CSV)
    modelos, metricas = entrenar_modelos(df_train)
    guardar_modelos(modelos, MODELS)
    metricas.to_csv(OUTPUTS / "resumen_metricas_modelos.csv", index=False)

pred, semifinalistas, top10 = predecir_cuartos(modelos, CUARTOS_CSV, n_simulaciones=10000)

pred.to_csv(OUTPUTS / "prediccion_cuartos_a_semifinales.csv", index=False)
pred.to_csv(OUTPUTS / "predicciones_cuartos_mundial_2026.csv", index=False)
semifinalistas.to_csv(OUTPUTS / "semifinalistas_estimados_mundial_2026.csv", index=False)
top10.to_csv(OUTPUTS / "top10_marcadores_cuartos.csv", index=False)

# Gráfico simple de probabilidad de clasificación
fig, ax = plt.subplots(figsize=(10, 5))
y = range(len(pred))
ax.barh(y, pred["prob_clasifica_home"], label="Local")
ax.barh(y, -pred["prob_clasifica_away"], label="Visitante")
ax.set_yticks(list(y))
ax.set_yticklabels(pred["home_team"] + " vs " + pred["away_team"])
ax.set_xlabel("Probabilidad de clasificación (%)")
ax.set_title("Probabilidad estimada de avanzar a semifinales")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUTS / "panel_cuartos_semifinalistas.png", dpi=160)
plt.close()

print("Predicción de cuartos generada correctamente.")
print(pred[["home_team", "away_team", "marcador_estimado", "prob_home_win", "prob_draw", "prob_away_win", "prob_clasifica_home", "prob_clasifica_away", "candidato_semifinales"]])
