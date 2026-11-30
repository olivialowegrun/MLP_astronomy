# MLP_astronomy
# Clasificación de Objetos Celestes (MLP)

Modelo de red neuronal multicapa (MLP) hecho con **NumPy** para clasificar objetos del archivo `star_classification.csv` en tres clases: **Galaxia**, **Estrella** y **Cuásar**.

## Qué hace el código

1. **Preprocesamiento:** selecciona `u`, `g`, `r`, `i`, `z` y `redshift`, crea los colores `u_g`, `g_r`, `r_i` y `g_z`, comprueba valores nulos, pasa las clases a números (`0`, `1`, `2`), normaliza los datos y divide en train (`80%`) y test (`20%`).
2. **Visualización previa:** muestra un mapa de calor con las correlaciones entre las bandas fotométricas (`u`, `g`, `r`, `i`, `z`).
3. **Entrenamiento:** entrena un MLP con `8` neuronas en la capa oculta, activación **ReLU**, salida **Softmax** y descenso de gradiente durante `1000` épocas (`learning_rate = 0.1`).
4. **Evaluación:** calcula el *accuracy* en test, muestra la **matriz de confusión** y mide el tiempo total de ejecución.

## Reproducibilidad

El código fija semillas aleatorias (`np.random.seed(42)` y `random_state=42`) en la división de datos y en la inicialización de pesos para que los resultados sean reproducibles.

## Requisitos

* `numpy`
* `pandas`
* `scikit-learn`
* `matplotlib`

## Ejecución

Pon `star_classification.csv` junto al script y ejecuta:

```bash
python script.py
```