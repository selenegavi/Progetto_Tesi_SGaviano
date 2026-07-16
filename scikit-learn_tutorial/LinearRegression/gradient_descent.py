import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression

X, y = make_regression(n_samples=100, n_features=1, noise=15, random_state=42)#Genera 100 data points con una features e un po' di rumore per renderlo un po' più realistico
y = y.reshape(-1, 1)
m = X.shape[0]

X_b = np.c_[np.ones((m, 1)), X] #Si aggiunge una colonna a X per considerare il termine intersezione del modello

theta = np.array([[2.0], [3.0]]) #Si inizializzano i parametri del modello con dei valori iniziali

plt.figure(figsize=(10, 5))
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, X_b.dot(theta), color="green", label="Initial Line (No GD)")
plt.xlabel("Feature")
plt.ylabel("Target")
plt.title("Linear Regression Without Gradient Descent")
plt.legend()
plt.show()

#APPLICAZIONE DELLA DISCESA DEL GRADIENTE

learning_rate = 0.1 #Setta il learning rate
n_iterations = 100 #e il numero di iterazioni per la discesa del gradiente da eseguire rispettivamente

for _ in range(n_iterations):

    y_pred = X_b.dot(theta)

    gradients = (2 / m) * X_b.T.dot(y_pred - y) #trova il gradiente della funzione di costo rispetto ai parametri

    theta -= learning_rate * gradients #aggiorna i parametri muovendosi in maniera opposta rispetto alla direzione del gradiente

plt.figure(figsize=(10, 5))
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, X_b.dot(theta), color="red", label="Optimized Line (With GD)")
plt.xlabel("Feature")
plt.ylabel("Target")
plt.title("Linear Regression With Gradient Descent")
plt.legend()
plt.show()