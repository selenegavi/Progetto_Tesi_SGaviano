import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#GENERAZIONE DI UN DATASET CASUALE

np.random.seed(42) #Scriviamo il seed che rappresenta il punto di partenza della sequenza di numeri casuali

X = np.random.rand(50, 1) * 100  #Crea un array di 50 elementi con una sola features e moltiplica tutti gli elementi per 100

Y = 3.5 * X + np.random.randn(50, 1) * 20 #Viene creata una variabile Y dipendente linearmente da X, ma con rumore casuale aggiunto

#CREAZIONE E ALLENAMENTO DEL MODELLO DI REGRESSIONE LINEARE

model = LinearRegression()
model.fit(X, Y)

#PREDIZIONE DEI VALORI DI Y

Y_pred = model.predict(X)

#VISUALIZZAZIONE DELLA LINEA DI REGRESSIONE 

plt.figure(figsize=(8,6)) 
plt.scatter(X, Y, color='blue', label='Data Points') 
plt.plot(X, Y_pred, color='red', linewidth=2, label='Regression Line') 
plt.title('Linear Regression on Random Dataset')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.show()

#PENDENZA E INTERSEZIONE

print("Slope (Coefficient):", model.coef_[0][0])
print("Intercept:", model.intercept_[0])