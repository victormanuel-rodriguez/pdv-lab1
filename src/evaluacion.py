import joblib
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import yaml
from pathlib import Path

# Leer parámetros
with open("params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

ruta_modelo = Path(params["rutas"]["modelo"])
ruta_metricas = Path(params["rutas"]["metricas"])

# Cargar modelo y datos de prueba
obj = joblib.load(ruta_modelo)
modelo = obj["modelo"]
X_test = obj["X_test"]
y_test = obj["y_test"]

# Predicciones
y_pred = modelo.predict(X_test)

# Calcular métricas
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

metricas = {
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2
}

# Guardar métricas
with open(ruta_metricas, "w", encoding="utf-8") as f:
    json.dump(metricas, f, indent=2, ensure_ascii=False)

print(f"✅ Métricas guardadas en {ruta_metricas}")
for k, v in metricas.items():
    print(f"   {k}: {v:.4f}")