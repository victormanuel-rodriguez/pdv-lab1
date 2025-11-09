import itertools
import json
from pathlib import Path
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

# ---------- Parámetros ----------
with open("params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

ruta_datos = Path(params["rutas"]["datos_procesados"])
ruta_modelo = Path(params["rutas"]["modelo"])
col_objetivo = params["objetivo"]["nombre"]
test_size = float(params["division"]["test_size"])
random_state = int(params["division"]["random_state"])

automl_cfg = params.get("automl", {})
objetivo_metric = automl_cfg.get("objetivo_metric", "rmse")
lista_modelos = automl_cfg.get("modelos", [{"nombre":"lineal","clase":"LinearRegression","params":{}}])

# ---------- Datos ----------
df = pd.read_csv(ruta_datos)
if col_objetivo not in df.columns:
    raise ValueError(f"No se encontró la columna objetivo '{col_objetivo}'.")
X = df.drop(columns=[col_objetivo])
y = df[col_objetivo]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

# ---------- Utilidades ----------
CLASES = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
}

def grid(param_dict):
    if not param_dict:
        return [dict()]
    keys = list(param_dict.keys())
    vals = [v if isinstance(v, list) else [v] for v in param_dict.values()]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

# ---------- Búsqueda simple ----------
resultados = []
mejor = {"score": float("inf"), "nombre": None, "params": None, "modelo": None}

for spec in lista_modelos:
    nombre = spec["nombre"]
    clase = spec["clase"]
    params_grid = grid(spec.get("params", {}))

    if clase not in CLASES:
        raise ValueError(f"Clase '{clase}' no implementada en este AutoML mínimo.")

    Clase = CLASES[clase]

    for hp in params_grid:
        modelo = Clase(**hp)
        modelo.fit(X_train, y_train)
        pred = modelo.predict(X_test)
        score = rmse(y_test, pred)  # criterio único

        resultados.append({
            "nombre": nombre,
            "clase": clase,
            "params": hp,
            "rmse": score
        })

        if score < mejor["score"]:
            mejor = {"score": score, "nombre": nombre, "params": hp, "modelo": modelo}

# ---------- Guardar mejor modelo + datos de prueba ----------
ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({
    "modelo": mejor["modelo"],
    "X_test": X_test,
    "y_test": y_test,
    "mejor_modelo": {
        "nombre": mejor["nombre"],
        "params": mejor["params"],
        "rmse": mejor["score"]
    },
    "ranking": sorted(resultados, key=lambda d: d["rmse"])
}, ruta_modelo)

print(f"✅ Mejor modelo: {mejor['nombre']} {mejor['params']} | RMSE={mejor['score']:.4f}")
print(f"Modelo guardado en: {ruta_modelo}")