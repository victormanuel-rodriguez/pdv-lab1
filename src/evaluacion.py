import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import yaml

with open("params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

ruta_modelo = Path(params["rutas"]["modelo"])
ruta_metricas = Path(params["rutas"]["metricas"])

obj = joblib.load(ruta_modelo)
modelo = obj["modelo"]
X_test = obj["X_test"]
y_test = obj["y_test"]
mejor_info = obj.get("mejor_modelo", {})
ranking = obj.get("ranking", [])

y_pred = modelo.predict(X_test)

mae  = float(mean_absolute_error(y_test, y_pred))
mse  = float(mean_squared_error(y_test, y_pred))
rmse = float(np.sqrt(mse))
r2   = float(r2_score(y_test, y_pred))

metricas = {
    "best_model": {
        "nombre": mejor_info.get("nombre"),
        "params": mejor_info.get("params"),
        "criterio": "min(RMSE)",
        "rmse_busqueda": mejor_info.get("rmse"),
    },
    "scores": {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    },
    "ranking_rmse": ranking[:5]  # top-5 para inspección rápida
}

with open(ruta_metricas, "w", encoding="utf-8") as f:
    json.dump(metricas, f, indent=2, ensure_ascii=False)

print(f"✅ Métricas guardadas en {ruta_metricas}")
print(f"Mejor modelo: {metricas['best_model']}")