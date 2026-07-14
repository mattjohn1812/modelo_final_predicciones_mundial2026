from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils_modelo import preparar_dataset_entrenamiento, entrenar_modelos, cargar_modelos, guardar_modelos, predecir_16avos

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

TRAIN_CSV = DATA / "dataset_modelo_train_ready_1993.csv"
R32_CSV = DATA / "dataset_16avos_2026_para_predecir.csv"

try:
    modelos = cargar_modelos(MODELS)
except Exception:
    df_train = preparar_dataset_entrenamiento(TRAIN_CSV)
    modelos, metricas = entrenar_modelos(df_train)
    guardar_modelos(modelos, MODELS)
    metricas.to_csv(OUTPUTS / "resumen_metricas_modelos.csv", index=False)

pred, octavistas, top10 = predecir_16avos(modelos, R32_CSV, n_simulaciones=10000)

# Conserva referencia del ganador oficial si viene en el fixture, sin usarla como predictor.
try:
    import pandas as pd
    fix = pd.read_csv(R32_CSV)[["match_number", "official_score", "official_winner"]]
    pred = pred.merge(fix, on="match_number", how="left")
    octavistas = octavistas.merge(fix[["match_number", "official_winner"]], on="match_number", how="left")
except Exception:
    pass

pred.to_csv(OUTPUTS / "prediccion_16avos_a_octavos.csv", index=False)
pred.to_csv(OUTPUTS / "predicciones_16avos_mundial_2026.csv", index=False)
octavistas.to_csv(OUTPUTS / "clasificados_octavos_mundial_2026.csv", index=False)
top10.to_csv(OUTPUTS / "top10_marcadores_16avos.csv", index=False)

fig, ax = plt.subplots(figsize=(12, 8))
y = range(len(pred))
ax.barh(y, pred["prob_clasifica_home"], label="Local")
ax.barh(y, -pred["prob_clasifica_away"], label="Visitante")
ax.set_yticks(list(y))
ax.set_yticklabels(pred["home_team"] + " vs " + pred["away_team"], fontsize=8)
ax.set_xlabel("Probabilidad de clasificación (%)")
ax.set_title("Probabilidad estimada de avanzar a octavos")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUTS / "panel_16avos_octavistas.png", dpi=160)
plt.close()

print("Predicción de 16avos/ronda de 32 generada correctamente.")
print(pred[["home_team", "away_team", "marcador_estimado", "prob_home_win", "prob_draw", "prob_away_win", "prob_clasifica_home", "prob_clasifica_away", "candidato_octavos"]])
