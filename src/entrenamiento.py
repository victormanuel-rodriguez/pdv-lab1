import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import yaml
from pathlib import Path

# Leer parámetros
with open("params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

ruta_datos = Path(params["rutas"]["datos_procesados"])
ruta_modelo = Path(params["rutas"]["modelo"])
col_objetivo = params["objetivo"]["nombre"]

test_size = float(params["division"]["test_size"])
random_state = int(params["division"]["random_state"])

# Cargar datos
df = pd.read_csv(ruta_datos)
if col_objetivo not in df.columns:
    raise ValueError(f"No se encontró la columna objetivo '{col_objetivo}' en los datos procesados.")

X = df.drop(columns=[col_objetivo])
y = df[col_objetivo]

# División en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

# Entrenar modelo de regresión lineal
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Guardar modelo y datos de prueba para evaluación
ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"modelo": modelo, "X_test": X_test, "y_test": y_test}, ruta_modelo)
print(f"✅ Modelo entrenado y guardado en: {ruta_modelo}")