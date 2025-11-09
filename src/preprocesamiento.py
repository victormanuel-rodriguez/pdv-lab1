import pandas as pd
import yaml
from pathlib import Path

# Leer parámetros
with open("params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

ruta_entrada = Path(params["rutas"]["datos_entrada"])
ruta_salida = Path(params["rutas"]["datos_procesados"])
col_objetivo = params["objetivo"]["nombre"]

# Cargar dataset
df = pd.read_csv(ruta_entrada)

# Validar existencia de la columna objetivo
if col_objetivo not in df.columns:
    raise ValueError(f"La columna objetivo '{col_objetivo}' no existe en el dataset.")

# Verificar valores faltantes y reemplazar con la media
if df.isnull().sum().any():
    df = df.fillna(df.mean(numeric_only=True))

# Guardar dataset procesado
ruta_salida.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(ruta_salida, index=False)
print(f"✅ Datos procesados guardados en: {ruta_salida}")