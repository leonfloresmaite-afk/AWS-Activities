# Práctica 7 — Segmentación de clientes mediante K-Means y PCA en AWS EC2

## Descripción

Implementación de un pipeline de aprendizaje automático no supervisado para la segmentación de clientes de comercio electrónico, utilizando Python, Scikit-learn y una instancia Ubuntu en AWS EC2.

## Objetivos

- Generar un dataset sintético multivariado.
- Estandarizar las variables mediante StandardScaler.
- Determinar el número óptimo de clusters.
- Evaluar métricas de validación interna.
- Reducir la dimensionalidad mediante PCA.
- Serializar y validar los artefactos del modelo.

## Tecnologías utilizadas

- AWS EC2
- Ubuntu
- Visual Studio Code
- SSH
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Git y GitHub

## Dataset

Se generaron 1,200 registros sintéticos mediante make_blobs, considerando seis variables de comportamiento de clientes y cuatro centros iniciales.

## Resultados

| K | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|
| 2 | 0.5356 | 0.8384 | 1645.3269 |
| 3 | 0.6194 | 0.5333 | 2295.5425 |
| 4 | 0.6863 | 0.4625 | 4846.2292 |
| 5 | 0.5854 | 0.8195 | 3992.5130 |

El número óptimo de clusters seleccionado fue K = 4.

Cada cluster contiene 300 clientes, correspondientes al 25% del dataset.

## Reducción de dimensionalidad

- Dimensiones originales: 6.
- Dimensiones finales: 2.
- Varianza explicada por PC1: 65.73%.
- Varianza explicada por PC2: 21.90%.
- Varianza total retenida: 87.63%.
- Varianza no retenida: 12.37%.

## Artefactos generados

| Archivo | Descripción |
|---|---|
| practica_segmentacion_ec2.py | Código fuente |
| modelo_kmeans_clientes.pkl | Modelo K-Means entrenado |
| scaler_clientes.pkl | Escalador de variables |
| pca_clientes.pkl | Modelo de reducción dimensional |
| resultados.txt | Resultados de ejecución |
| requirements.txt | Dependencias |

## Validación de inferencia

Se cargaron exitosamente los tres artefactos mediante Joblib y se procesó un cliente sintético de prueba.

El modelo asignó al cliente al cluster 3 y generó las coordenadas PCA (-1.0411213, -0.51449717).

## Instalación y ejecución

Crear un entorno virtual de Python:

    python3 -m venv venv
    source venv/bin/activate

Instalar las dependencias:

    pip install -r requirements.txt

Ejecutar el pipeline:

    python3 practica_segmentacion_ec2.py

## Integración en producción

Los artefactos serializados pueden almacenarse en AWS S3 y cargarse desde una API REST desplegada en AWS EC2.

El escalador transforma las variables de entrada. K-Means asigna el segmento del cliente utilizando las seis variables estandarizadas, mientras que PCA genera una representación bidimensional de esas mismas variables.

## Conclusión personal

Durante esta práctica implementé un pipeline de aprendizaje no supervisado en AWS EC2. Determiné que K = 4 es la mejor configuración evaluada, debido a que obtuvo el mayor coeficiente de Silueta (0.6863), el menor índice Davies-Bouldin (0.4625) y el mayor índice Calinski-Harabasz (4846.2292).

Mediante PCA logré reducir las seis dimensiones originales a dos componentes principales, conservando el 87.63% de la varianza total.

La serialización y validación de los tres artefactos permitieron comprobar que pueden reutilizarse sin volver a entrenar el modelo, facilitando su futura integración con una API REST y AWS S3.

Finalmente, considero que esta metodología tiene aplicaciones en la segmentación comercial, aunque sería necesario utilizar datos reales para validar su funcionamiento en producción.