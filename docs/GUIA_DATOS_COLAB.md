# Guía de datos para Colab

Para ejecutar el notebook en Google Colab se requiere subir como mínimo:

```text
utils_modelo.py
data/dataset_modelo_train_ready_1993.csv
data/dataset_cuartos_2026_para_predecir.csv
requirements.txt
```

Si los archivos se suben directamente al panel de Colab sin carpetas, el notebook también puede trabajar con rutas alternativas siempre que se ajusten las variables `TRAIN_CSV` y `CUARTOS_CSV`.

El dataset de entrenamiento permite ajustar los modelos. El fixture de cuartos se utiliza únicamente para predicción.
