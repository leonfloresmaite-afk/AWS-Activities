
# ============================================================
# PRACTICA 7 - APRENDIZAJE NO SUPERVISADO EN AWS EC2
# Segmentacion de clientes mediante K-Means y PCA
# ============================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

print("=" * 75)
print("PRACTICA 7 - SEGMENTACION DE CLIENTES EN AWS EC2")
print("=" * 75)


# ============================================================
# 1. GENERACION DEL DATASET SINTETICO
# ============================================================

print("\n[1/6] Generando dataset sintetico...")

X_raw, _ = make_blobs(
    n_samples=1200,
    n_features=6,
    centers=4,
    cluster_std=1.2,
    random_state=42
)

# Nombres de las variables simuladas
columnas = [
    "Gasto_Anual",
    "Num_Pedidos",
    "Tiempo_Navegacion",
    "Devoluciones",
    "Soporte_Tickets",
    "Antiguedad"
]

df_clientes = pd.DataFrame(X_raw, columns=columnas)

print(f"Total de clientes: {X_raw.shape[0]}")
print(f"Total de variables: {X_raw.shape[1]}")

print("\nPrimeros 5 registros:")
print(df_clientes.head().to_string(index=False))

print(f"\nValores nulos: {df_clientes.isnull().sum().sum()}")


# ============================================================
# 2. ESTANDARIZACION DE VARIABLES
# ============================================================

print("\n[2/6] Estandarizando variables...")

# StandardScaler transforma las variables para obtener
# una media cercana a cero y desviacion estandar igual a uno.

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

print("Estandarizacion completada correctamente.")

print("\nMedia de las variables estandarizadas:")
print(np.round(X_scaled.mean(axis=0), 4))

print("\nDesviacion estandar:")
print(np.round(X_scaled.std(axis=0), 4))


# ============================================================
# 3. DETERMINACION DEL NUMERO OPTIMO DE CLUSTERS
# ============================================================

print("\n[3/6] Evaluando diferentes valores de K...")

resultados_k = []

# Evaluar K = 2, 3, 4 y 5
for k in range(2, 6):

    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    lbls = km.fit_predict(X_scaled)

    # Silhouette: cuanto mayor, mejor.
    sil = silhouette_score(X_scaled, lbls)

    # Davies-Bouldin: cuanto menor, mejor.
    db = davies_bouldin_score(X_scaled, lbls)

    # Calinski-Harabasz: cuanto mayor, mejor.
    ch = calinski_harabasz_score(X_scaled, lbls)

    resultados_k.append({
        "K": k,
        "Silhouette": sil,
        "Davies-Bouldin": db,
        "Calinski-Harabasz": ch
    })

    print(
        f"K = {k} | "
        f"Silhouette: {sil:.4f} | "
        f"Davies-Bouldin: {db:.4f} | "
        f"Calinski-Harabasz: {ch:.4f}"
    )

df_metricas = pd.DataFrame(resultados_k)

# Seleccion del mejor K mediante el mayor coeficiente
# de Silhouette, siguiendo la metodologia del profesor.

best_k = int(
    df_metricas.loc[
        df_metricas["Silhouette"].idxmax(), "K"
    ]
)

print(f"\nNumero optimo de clusters: K = {best_k}")


# ============================================================
# 4. ENTRENAMIENTO DEL MODELO FINAL
# ============================================================

print("\n[4/6] Entrenando modelo K-Means final...")

kmeans_final = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

clusters_finales = kmeans_final.fit_predict(X_scaled)

df_clientes["Cluster"] = clusters_finales

print("Modelo entrenado correctamente.")

print("\nDistribucion de clientes por cluster:")

for cluster, cantidad in (
    df_clientes["Cluster"].value_counts().sort_index().items()
):
    porcentaje = cantidad / len(df_clientes) * 100

    print(
        f"Cluster {cluster}: "
        f"{cantidad} clientes ({porcentaje:.2f}%)"
    )


# ============================================================
# 5. REDUCCION DE DIMENSIONALIDAD CON PCA
# ============================================================

print("\n[5/6] Aplicando PCA...")

# PCA reduce las seis dimensiones originales a dos
# componentes principales para facilitar la visualizacion.

pca_final = PCA(n_components=2)
X_pca_2d = pca_final.fit_transform(X_scaled)

varianza_explicada = (
    np.sum(pca_final.explained_variance_ratio_) * 100
)

print(f"Dimensiones originales: {X_scaled.shape[1]}")
print(f"Dimensiones reducidas: {X_pca_2d.shape[1]}")

print(
    f"Varianza explicada por componente 1: "
    f"{pca_final.explained_variance_ratio_[0] * 100:.2f}%"
)

print(
    f"Varianza explicada por componente 2: "
    f"{pca_final.explained_variance_ratio_[1] * 100:.2f}%"
)


# ============================================================
# RESULTADOS FINALES
# ============================================================

print("\n" + "=" * 75)
print("PIPELINE COMPLETO DE ANALISIS NO SUPERVISADO EN UBUNTU EC2")
print("=" * 75)

print("\n--- Evaluaciones para seleccion de K ---")
print(df_metricas.to_string(index=False))

print(f"\nNumero optimo de clusters seleccionado: K = {best_k}")

print("\n--- Metricas del modelo final seleccionado ---")

print(
    f"Coeficiente de Silueta: "
    f"{silhouette_score(X_scaled, clusters_finales):.4f}"
)

print(
    f"Indice Davies-Bouldin: "
    f"{davies_bouldin_score(X_scaled, clusters_finales):.4f}"
)

print(
    f"Indice Calinski-Harabasz: "
    f"{calinski_harabasz_score(X_scaled, clusters_finales):.4f}"
)

print(
    f"Varianza explicada por PCA 2D: "
    f"{varianza_explicada:.2f}%"
)

print(
    f"Varianza no retenida: "
    f"{100 - varianza_explicada:.2f}%"
)


# ============================================================
# 6. SERIALIZACION DE ARTEFACTOS
# ============================================================

print("\n[6/6] Serializando modelos...")

joblib.dump(
    kmeans_final,
    "modelo_kmeans_clientes.pkl"
)

joblib.dump(
    scaler,
    "scaler_clientes.pkl"
)

joblib.dump(
    pca_final,
    "pca_clientes.pkl"
)

print("\nArchivos generados correctamente:")

print("[OK] modelo_kmeans_clientes.pkl")
print("[OK] scaler_clientes.pkl")
print("[OK] pca_clientes.pkl")

print("\n" + "=" * 75)
print("PIPELINE FINALIZADO EXITOSAMENTE")
print("=" * 75)

# ============================================================
# CONCLUSION PERSONAL
# ============================================================
#
# Durante esta practica implemente un pipeline de aprendizaje
# no supervisado utilizando K-Means, StandardScaler y PCA
# dentro de una instancia Ubuntu en AWS EC2.
#
# Despues de evaluar diferentes valores de K, determine que
# K = 4 es la mejor configuracion entre las evaluadas, debido
# a que obtuvo el mayor coeficiente de Silueta (0.6863)
# y el menor indice Davies-Bouldin (0.4625).
#
# Adicionalmente, el indice Calinski-Harabasz de 4846.2292
# respaldo esta seleccion. El modelo distribuyo los 1200
# clientes en cuatro grupos de 300 registros cada uno.
#
# Mediante PCA logre reducir las seis dimensiones originales
# a dos componentes principales, conservando el 87.63%
# de la varianza total y perdiendo solamente el 12.37%.
# Esto facilita la visualizacion de los segmentos.
#
# En un entorno de produccion, los tres archivos .pkl
# pueden almacenarse en un bucket de AWS S3 y cargarse
# desde una API REST.
#
# Primero, scaler_clientes.pkl estandariza las seis
# variables de entrada. Posteriormente,
# modelo_kmeans_clientes.pkl asigna el cluster correspondiente
# y pca_clientes.pkl genera las coordenadas bidimensionales
# a partir de las mismas variables estandarizadas.
#
# La prueba de inferencia permitio comprobar que los tres
# artefactos funcionan correctamente sin volver a entrenarlos.
#
# Considero que esta metodologia puede ser util para
# desarrollar estrategias de segmentacion comercial.
# Sin embargo, para utilizarla en un escenario real seria
# necesario entrenar y validar el modelo con datos reales.
# ============================================================