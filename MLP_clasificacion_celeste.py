import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
import time

start_time = time.perf_counter()

# CARGA Y LIMPIEZA DEL DATASET
# Cargamos del dataset
df = pd.read_csv("star_classification.csv")

# Visualizamos las columnas para posteriormente selecionar aquellas con las que trabajar.
print(list(df.columns))

# Para el preprocesamiento seleccionamos estrictamente las bandas fotométricas y el redshift.
selected_features = ["u", "g", "r", "i", "z", "redshift"]
df_subset = df[selected_features].copy() # Copiamos en el subset las características que hemos seleccionado...
df_subset["class"] = df["class"] # y la clasificación.

df_subset["u_g"] = df_subset["u"] - df_subset["g"] # Añadimos nuevas variables de colores
df_subset["g_r"] = df_subset["g"] - df_subset["r"]
df_subset["r_i"] = df_subset["r"] - df_subset["i"]
df_subset["g_z"] = df_subset["g"] - df_subset["z"]
df_subset["u_z"] = df_subset["u"] - df_subset["z"]

# Visualización de correlaciones entre bandas fotométricas
photometric_bands = ["u", "g", "r", "i", "z"]
corr = df_subset[photometric_bands].corr()

plt.figure(figsize=(7, 5))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlación")
plt.xticks(range(len(photometric_bands)), photometric_bands, rotation=45, ha="right")
plt.yticks(range(len(photometric_bands)), photometric_bands)
plt.title("Correlaciones - Bandas Fotométricas")
plt.tight_layout()
plt.show()

selected_features = ["u", "g", "r", "i", "z", "redshift", "u_g", "g_r", "r_i", "g_z", "u_z"] # Actualizamos features

# Primero comprobamos si realmente existen valores nulos en nuestro subset.
print("\nContamos los valores nulos = ")
null_counts = df_subset.isnull().sum()
print(null_counts) # Como no hay valores nulos, no tenemos que eliminar los NaN

# Separación de características (X) y etiquetas (y)
X = df_subset[selected_features]

# Convertimos las clases de texto a (0, 1, 2) y obtenemos las etiquetas (y) reemplazadas por números.
class_mapping = {"GALAXY": 0, "STAR": 1, "QSO": 2}
y = df_subset["class"].map(class_mapping)

# Se normalizan los datos numéricos para la estabilidad del descenso del gradiente.
media = np.mean(X, axis=0)
desviacion = np.std(X, axis=0)
X_scaled = (X - media) / (desviacion + 1e-8) # Le sumamos un valor muy pequeño para que no quede igual a 0

# Revolvemos aleatoriamente los datos.
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y.values, test_size=0.2, random_state=42, stratify=y)
# 'stratify=y' garantiza que las proporciones de las 3 clases sean idénticas en train y test.

# FUNCIONES
def relu(z):
    return np.maximum(0, z)

def softmax(z):
    # Estabilidad numérica restando el máximo por fila
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True)) # Le restamos el máximo para no tener overflow por exp altas
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def one_hot(y_labels, num_classes): # Devuelve una matriz identidad tamaño num_clases...
    return np.eye(num_classes)[y_labels] # cambiando las filas según y_labels

# ENTRENAMIENTO DEL MODELO
np.random.seed(42) # Para la reproducibilidad
n_samples, n_features = X_train.shape # Devuelve una tupla con las dimensiones de la matriz
n_classes = 3  # Galaxia, estrella, cuásar
hidden_dim = 4 # Número de neuronas para la capa oculta

# Inicialización de pesos (W) y sesgos o umbrales (b) para la Capa Oculta y la Capa de Salida
W1 = np.random.randn(n_features, hidden_dim) * np.sqrt(2.0 / n_features)
b1 = np.zeros((1, hidden_dim))

W2 = np.random.randn(hidden_dim, n_classes) * np.sqrt(2.0 / hidden_dim)
b2 = np.zeros((1, n_classes))

learning_rate = 0.1 # Tasa de aprendizaje
epocas = 1000
Y_train_oh = one_hot(y_train, n_classes)

print("\nEntrenando la red neuronal con descenso de gradiente aplicando Softmax y capa oculta (MLP)")

for epoca in range(epocas):
    # Forward propagation
    Z1 = np.dot(X_train, W1) + b1 # Z1 = XW1 + b1
    A1 = relu(Z1) # Aplicamos la activación no lineal ReLU (h)
    
    Z2 = np.dot(A1, W2) + b2  # Z2 = A1W2 + b2
    probs = softmax(Z2) # Le aplicamos la función de activación Softmax

    # Backpropagation
    error = probs - Y_train_oh # delta(2)
    
    # Gradientes de la capa de salida
    dW2 = (1 / n_samples) * np.dot(A1.T, error) # La transpuesta para poder realizar el producto 
    db2 = (1 / n_samples) * np.sum(error, axis=0, keepdims=True)
    
    # Propagación hacia atrás a través de la capa oculta
    dA1 = np.dot(error, W2.T)
    dZ1 = dA1 * (Z1 > 0) # Derivada de ReLU
    dW1 = (1 / n_samples) * np.dot(X_train.T, dZ1)
    db1 = (1 / n_samples) * np.sum(dZ1, axis=0, keepdims=True)

    # Actualización de parámetros
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

# EVALUACIÓN DEL MODELO
test_Z1 = np.dot(X_test, W1) + b1
test_A1 = relu(test_Z1)
test_scores = np.dot(test_A1, W2) + b2
test_probs = softmax(test_scores)
y_pred = np.argmax(test_probs, axis=1) # Para devolver la clase con porcentaje mayor

# Cálculo del Accuracy
fallos = np.sum(y_pred != y_test)  # Cuenta cuántas veces la predicción no fue la real
total_muestras = len(y_test)
accuracy = 1.0 - (fallos / total_muestras)

# Cálculo de la matriz de confusión numérica
cm = confusion_matrix(y_test, y_pred)

print(f"\nEntrenamiento completado")
print(f"Precisión o accuracy: {accuracy * 100:.2f}%")
print("\nMatriz de Confusión:")
print(cm)

# VISUALIZACIÓN DE RESULTADOS
print("\nVisualizaciones de resultados")

class_names = ["Galaxia", "Estrella", "Cuásar"]
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

plt.figure(figsize=(8, 6))
disp.plot(cmap=plt.cm.Blues, ax=plt.gca())
plt.title("Matriz de Confusión - MLP con Softmax")
plt.xlabel("Clase Predicha")
plt.ylabel("Clase Real")
plt.grid(False) # Evita que salgan líneas de rejilla sobre el mapa de calor
plt.show()

end_time = time.perf_counter()

total_time = end_time - start_time
print(f"Total time = {total_time}")