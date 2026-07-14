from pathlib import Path
from utils_modelo import preparar_dataset_entrenamiento, entrenar_modelos, cargar_modelos, guardar_modelos, predecir_cuartos, proyectar_finalistas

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

pred_cuartos, semifinalistas, top10_cuartos = predecir_cuartos(modelos, CUARTOS_CSV, n_simulaciones=10000)
pred_semis, finalistas, top10_semis, fixture_semis = proyectar_finalistas(
    modelos, CUARTOS_CSV, pred_cuartos, DATA / "dataset_semifinales_estimado_para_predecir.csv", n_simulaciones=10000
)

pred_semis.to_csv(OUTPUTS / "prediccion_semifinales_a_final.csv", index=False)
finalistas.to_csv(OUTPUTS / "finalistas_estimados_mundial_2026.csv", index=False)
top10_semis.to_csv(OUTPUTS / "top10_marcadores_semifinales.csv", index=False)

ruta = pred_cuartos[["match_number", "home_team", "away_team", "marcador_estimado", "candidato_semifinales"]].copy()
ruta["fase"] = "Cuartos de final"
ruta = ruta.rename(columns={"candidato_semifinales": "clasificado_estimado"})
semis_ruta = pred_semis[["match_number", "home_team", "away_team", "marcador_estimado", "candidato_final"]].copy()
semis_ruta["fase"] = "Semifinal"
semis_ruta = semis_ruta.rename(columns={"candidato_final": "clasificado_estimado"})
ruta_final = ruta[["fase", "match_number", "home_team", "away_team", "marcador_estimado", "clasificado_estimado"]]
ruta_final = __import__('pandas').concat([ruta_final, semis_ruta[["fase", "match_number", "home_team", "away_team", "marcador_estimado", "clasificado_estimado"]]], ignore_index=True)
ruta_final.to_csv(OUTPUTS / "ruta_predicha_cuartos_a_final.csv", index=False)

print("Proyección de finalistas generada correctamente.")
print("Semifinalistas estimados:")
print(semifinalistas)
print("Finalistas estimados:")
print(finalistas)
