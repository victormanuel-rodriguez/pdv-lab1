# Laboratorio 1 - Product Development

Autor: Víctor Rodríguez  
Fecha: [colocar fecha]

---

## v1
**Commit:** Pipeline base reproducible  
**Descripción:**  
Primera versión del proyecto. Se construyó el pipeline con Git y DVC, usando el dataset original (dataset_v1.csv).  
Incluye las tres etapas principales: preprocess, train y evaluate.  
Se verificó la ejecución completa con `dvc repro`.

**Métricas:**  
MAE: 0.5332  
MSE: 0.5559  
RMSE: 0.7456  
R2: 0.5758  

---

## v2
**Commit:** Dataset v2 - limpieza básica  
**Descripción:**  
Se aplicaron reglas de limpieza (duplicados, nulos, valores no positivos).  
El dataset resultó sin cambios efectivos, por lo que las métricas se mantuvieron iguales a la versión anterior.

**Métricas:**  
MAE: 0.5332  
MSE: 0.5559  
RMSE: 0.7456  
R2: 0.5758  

---

## v3
**Commit:** Dataset v3 - transformaciones  
**Descripción:**  
Se aplicaron transformaciones logarítmicas y normalización de variables geográficas.  
El modelo mejoró ligeramente el rendimiento.

**Métricas:**  
MAE: 0.5363  
MSE: 0.5293  
RMSE: 0.7276  
R2: 0.5960  

---

## v4
**Commit:** Dataset v4 - ingeniería de variables  
**Descripción:**  
Se generaron nuevas variables derivadas (ratios por household).  
Esto produjo una mejora clara en las métricas.

**Métricas:**  
MAE: 0.5167  
MSE: 0.4795  
RMSE: 0.6925  
R2: 0.6341  

---

Cada versión fue registrada con su respectivo commit y tag en Git.  
Los datasets fueron añadidos con DVC y el pipeline se reprodujo con `dvc repro` en cada iteración.
