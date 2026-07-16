import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

#CARICAMENTO DEL DATASET E PREPARAZIONE DELLE FEATURES E DELLE VARIABILI TARGET

iris = load_iris()


data = pd.DataFrame(iris.data, columns=iris.feature_names)
data['Species'] = iris.target

X = data.drop("Species", axis=1)
y = data['Species']
print(data.head())

#CODIFICA E SEPARAZIONE DEI DATI 

le = LabelEncoder()#'Species' è una variabile categorica, dunque usiamo LabelEncoder per trasformarla in forma numerica---> Naive Bayes richiede input numerici
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#CREAZIONE E ALLENAMENTO DEL MODELLO

gnb = GaussianNB()

gnb.fit(X_train, y_train)

#STAMPA DELLA DISTRIBUZIONE GAUSSIANA IN 1D PER TUTTE LE FEATURES


feature_names = iris.feature_names
num_features = len(feature_names)
num_classes = len(np.unique(y))

X_np = X.to_numpy() #converte l'oggetto pandas in un array numpy

for feature_index in range(num_features):
    feature_name = feature_names[feature_index]
    x_vals = np.linspace(X_np[:, feature_index].min(), X_np[:, feature_index].max(), 200)#genera 200 valori distruibuiti in maniera equidistante tra il max e il min di ogni feature

    plt.figure(figsize=(8, 4))

    for cls in range(num_classes):
        mean = gnb.theta_[cls, feature_index]
        std = np.sqrt(gnb.var_[cls, feature_index])
        y_vals = norm.pdf(x_vals, mean, std)
        plt.plot(x_vals, y_vals, label=f"Class {cls} ({iris.target_names[cls]})")

    plt.title(f"Gaussian Distribution - {feature_name}")
    plt.xlabel(feature_name)
    plt.ylabel("Probability Density")
    plt.legend()
    plt.grid(True)

    plt.show()

#Ci restituisce 4 grafici diversi perché ne restituisce uno per ogni feature

#PREDIZIONI

y_pred = gnb.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"The Accuracy of Prediction on Iris Flower is: {accuracy}")