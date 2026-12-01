# Detección de Fraudes Bancarios con Machine Learning en AWS EC2

## Descripción

Práctica de entrenamiento, optimización y evaluación de un modelo Random Forest para la detección de transacciones bancarias fraudulentas, utilizando una instancia Ubuntu en AWS EC2.

## Tecnologías utilizadas

- Python 3.14.3
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Boto3
- AWS EC2
- Git y GitHub
- Visual Studio Code mediante Remote SSH

## Metodología

1. Generación de 1,000 transacciones bancarias simuladas.
2. División estratificada de datos: 80% entrenamiento y 20% prueba.
3. Estandarización mediante StandardScaler.
4. Entrenamiento de Random Forest.
5. Optimización mediante GridSearchCV.
6. Validación cruzada de cinco particiones.
7. Evaluación de métricas de clasificación.
8. Serialización del modelo y del escalador.

## Resultados

| Métrica | Resultado |
|---|---:|
| Accuracy | 94% |
| Precision de fraude | 0.71 |
| Recall de fraude | 0.71 |
| F1-score de fraude | 0.71 |
| ROC-AUC de prueba | 0.8319 |
| ROC-AUC de validación cruzada | 0.9263 |

## Mejores hiperparámetros

- criterion: entropy
- max_depth: 8
- n_estimators: 100

## Matriz de confusión

| Clase real | Predicción normal | Predicción fraude |
|---|---:|---:|
| Normal | 173 | 6 |
| Fraude | 6 | 15 |

## Instalación y ejecución

Crear el entorno virtual:

`python3 -m venv venv`

Activar el entorno virtual:

`source venv/bin/activate`

Instalar las dependencias:

`pip install -r requirements.txt`

Ejecutar el modelo:

`python3 practica_fraude_ec2.py`

## Artefactos generados

- **modelo_fraude_opt.pkl:** modelo Random Forest optimizado.
- **scaler_fraude.pkl:** escalador utilizado durante el entrenamiento.
- **resultados.txt:** evidencia de ejecución del modelo.

## Conclusión personal

Durante esta práctica logré implementar un flujo completo de Machine Learning en AWS EC2, desde la generación de datos hasta la serialización del modelo entrenado.

El modelo obtuvo una exactitud del 94%, un Recall de aproximadamente 71% para la clase Fraude y un ROC-AUC de 0.8319. Estos resultados muestran una buena capacidad de discriminación, aunque todavía existe margen de mejora, debido a que seis transacciones fraudulentas no fueron detectadas.

La serialización del modelo y del escalador permite reutilizarlos sin repetir el entrenamiento. Ambos archivos podrían almacenarse en AWS S3 y utilizarse posteriormente desde una API para realizar predicciones sobre nuevas transacciones.

## Limitaciones y mejoras futuras

Los datos utilizados son simulados, por lo que sería necesario evaluar el modelo con transacciones reales antes de considerar su implementación en producción.

Como mejora futura, se propone integrar StandardScaler dentro de un Pipeline para evitar fugas de información durante la validación cruzada, así como explorar técnicas que permitan incrementar el Recall de la clase minoritaria.