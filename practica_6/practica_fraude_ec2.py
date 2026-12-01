
import pandas as pd
import numpy as np
import joblib
import boto3
import io

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print("=" * 65)
print("DETECCION DE FRAUDES BANCARIOS - AWS EC2")
print("=" * 65)

# ==========================================================
# 1. GENERACION DEL DATASET
# ==========================================================

# Simulamos 1000 transacciones bancarias con 8 características.
# Aproximadamente el 90% son normales y el 10% fraudulentas.

X_bank, y_bank = make_classification(
    n_samples=1000,
    n_features=8,
    weights=[0.90, 0.10],
    random_state=42
)

print("\n[1] Dataset generado correctamente")
print("Total de transacciones:", len(y_bank))
print("Transacciones normales:", np.sum(y_bank == 0))
print("Transacciones fraudulentas:", np.sum(y_bank == 1))

# ==========================================================
# 2. DIVISION DE LOS DATOS
# ==========================================================

# Separamos los datos en entrenamiento (80%) y prueba (20%).
# Stratify conserva la proporción de ambas clases.

X_train, X_test, y_train, y_test = train_test_split(
    X_bank,
    y_bank,
    test_size=0.20,
    random_state=42,
    stratify=y_bank
)

print("\n[2] Division de datos completada")
print("Registros de entrenamiento:", len(y_train))
print("Registros de prueba:", len(y_test))

# ==========================================================
# 3. ESCALADO DE CARACTERISTICAS
# ==========================================================

# Aplicamos la estandarización Z-score.
# El escalador se ajusta únicamente con el conjunto de entrenamiento.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n[3] Escalado completado")

# ==========================================================
# 4. OPTIMIZACION DE HIPERPARAMETROS
# ==========================================================

# Definimos las combinaciones que evaluará GridSearchCV.

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [3, 5, 8],
    'criterion': ['gini', 'entropy']
}

# Class_weight balanced ayuda a compensar el desbalance
# entre las transacciones normales y fraudulentas.

rf_base = RandomForestClassifier(
    random_state=42,
    class_weight='balanced'
)

# Utilizamos validación cruzada de 5 particiones.
# ROC-AUC será la métrica utilizada para seleccionar el modelo.

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

print("\n[4] Iniciando optimizacion con GridSearchCV...")

grid_search.fit(X_train_scaled, y_train)

best_rf = grid_search.best_estimator_

print("\nOptimizacion completada")
print("Mejores hiperparametros:", grid_search.best_params_)
print(f"ROC-AUC promedio CV: {grid_search.best_score_:.4f}")

# ==========================================================
# 5. EVALUACION FINAL
# ==========================================================

# Generamos las predicciones utilizando datos de prueba
# que no participaron en el entrenamiento.

y_pred_final = best_rf.predict(X_test_scaled)

y_proba_final = best_rf.predict_proba(
    X_test_scaled
)[:, 1]

print("\n" + "=" * 65)
print("RESULTADOS FINALES DEL MODELO")
print("=" * 65)

print("\nMatriz de confusion:")
print(confusion_matrix(y_test, y_pred_final))

print("\nReporte de clasificacion completo:")
print(
    classification_report(
        y_test,
        y_pred_final,
        target_names=['Normal (0)', 'Fraude (1)']
    )
)

roc_auc = roc_auc_score(y_test, y_proba_final)

print(f"\nMetrica ROC-AUC Score: {roc_auc:.4f}")

# ==========================================================
# 6. SERIALIZACION DE ARTEFACTOS
# ==========================================================

# Guardamos el modelo entrenado para reutilizarlo sin
# necesidad de repetir el proceso de entrenamiento.

joblib.dump(best_rf, 'modelo_fraude_opt.pkl')

# Guardamos el escalador para aplicar la misma transformación
# a las futuras transacciones bancarias.

joblib.dump(scaler, 'scaler_fraude.pkl')

print("\n[6] Archivos generados correctamente:")
print(" - modelo_fraude_opt.pkl")
print(" - scaler_fraude.pkl")

print("\n" + "=" * 65)
print("PRACTICA FINALIZADA EXITOSAMENTE")
print("=" * 65)

# ==========================================================
# CONCLUSION PERSONAL
# ==========================================================
#
# Durante esta practica logre entrenar y optimizar un modelo
# Random Forest en una instancia Ubuntu de AWS EC2 mediante
# GridSearchCV y validacion cruzada de cinco particiones.
#
# El modelo obtuvo una exactitud del 94%, un Recall de 0.71
# para la clase Fraude y un ROC-AUC de 0.8319 en prueba.
#
# Considero que el modelo presenta un buen desempeno para
# distinguir transacciones normales de fraudulentas, ya que
# logro detectar 15 de los 21 fraudes del conjunto de prueba.
#
# Sin embargo, los 6 fraudes no detectados representan una
# limitacion importante que deberia atenderse antes de
# implementar el modelo en un sistema bancario real.
#
# La serializacion del modelo y del escalador mediante joblib
# permite reutilizarlos sin repetir el entrenamiento.
#
# Estos archivos pueden almacenarse posteriormente en AWS S3
# y cargarse desde una API para realizar nuevas predicciones,
# conservando el mismo procesamiento de las caracteristicas.
#
# Finalmente, considero que el uso de AWS EC2 facilita el
# entrenamiento y despliegue de modelos de Machine Learning
# mediante una infraestructura remota y reproducible.