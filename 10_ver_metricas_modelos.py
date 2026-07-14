from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUTPUTS = BASE / "outputs"
metricas_csv = OUTPUTS / "resumen_metricas_modelos.csv"
if not metricas_csv.exists():
    raise FileNotFoundError("Ejecute primero 02_entrenar_predecir_modelos.py")

metricas = pd.read_csv(metricas_csv)
print(metricas)

fig, ax = plt.subplots(figsize=(8, 4))
plot_df = metricas.dropna(subset=["Accuracy"])
if not plot_df.empty:
    ax.bar(plot_df["modelo"], plot_df["Accuracy"])
    ax.set_ylabel("Accuracy")
    ax.set_title("Comparación de modelos para resultado")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "panel_metricas_modelos.png", dpi=160)
    plt.close()
print("Resumen de métricas guardado en outputs/.")
