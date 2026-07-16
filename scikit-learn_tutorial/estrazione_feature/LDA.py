import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from matplotlib.colors import ListedColormap

#CARICAMENTO DEL DATASET
#Carichiamo il dataset e lo trasformiamo in un Pandas Dataframe

iris = load_iris()
dataset = pd.DataFrame(columns=iris.feature_names, data=iris.data)#crea un dataframe dalle righe di dati
dataset['target'] = iris.target

X = dataset.iloc[:, 0:4].values #seleziona le prime quattro colonne delle caratteristiche
y = dataset.iloc[:, 4].values#seleziona la colonna del target

#PREPROCESSING DEI DATI

sc = StandardScaler()#ridimensiona le features
X_scaled = sc.fit_transform(X) 

le = LabelEncoder()#codifica le etichette categoriche come integrali
y_encoded = le.fit_transform(y)
#Divide il dataset in 80% come dati di train e nel 20% come dati di test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

#VISUALIZZA IL DATASET ORIGINALE IN 3D---> crea uno scatterplot 3D per visualizzare la distribuzione
#                                           dei dati originali

fig = plt.figure(figsize=(7,5))
ax = fig.add_subplot(111, projection='3d')#attiva la visualizzazione 3D
ax.scatter(X[:,0], X[:,1], X[:,2], c=y, cmap='rainbow', alpha=0.7, edgecolors='b') #colora i punti in base alla classe
ax.set_xlabel(iris.feature_names[0])
ax.set_ylabel(iris.feature_names[1])
ax.set_zlabel(iris.feature_names[2])
ax.set_title('Original Iris Dataset (3D)')
plt.show()

#CONFINI DI DECISIONE CON RANDOM FOREST SENZA LDA

#X_train_2D = X_train[:, :2]#prende tutte le righe ma solo le prime due colonne

#rf_without_lda = RandomForestClassifier(max_depth=2, random_state=0) #si inizializza il classificatore Random Forest
#rf_without_lda.fit(X_train_2D, y_train) #si allena il classificatore
#crea una griglia di punti:
#x_min, x_max = X_train_2D[:,0].min() - 1, X_train_2D[:,0].max() + 1 #---> servono per costruire il piano da visualizzare
#y_min, y_max = X_train_2D[:,1].min() - 1, X_train_2D[:,1].max() + 1 #---> servono per costruire il piano da visualizzare
#xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), #si costruisce una griglia di punti nel piano, si usa 0.02 per avere una 
 #                    np.arange(y_min, y_max, 0.02))#griglia molto fitta e un grafico più preciso

#Z = rf_without_lda.predict(np.c_[xx.ravel(), yy.ravel()]) #trasforma matrici 2D in vettori 1D combinando coordinate x e y---> predice quale classe assegnare a ogni punto della griglia
# Z = Z.reshape(xx.shape) #riporta le predizioni alla forma della griglia e serve per il plotting
cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF']) #definisce i colori delle regioni

# plt.figure(figsize=(7,5))
# plt.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light) #riempie le regioni di decisione con i colori--> decision boundary--> mostra come il modello divido lo spazio delle feature
# plt.scatter(X_train_2D[:,0], X_train_2D[:,1], c=y_train, cmap='rainbow', edgecolors='b') #disegna i dati di training sopra il piano colorato
# plt.xlabel(iris.feature_names[0]) #mette i nomi alle features
# plt.ylabel(iris.feature_names[1]) #mette i nomi alle features
# plt.title('Random Forest Decision Boundary Without LDA')
# plt.show()

#APPLICAZIONE DI LDA

lda = LinearDiscriminantAnalysis(n_components=2) #riduce le features a 2 componenti
X_train_lda = lda.fit_transform(X_train, y_train) #allena LDA con i dati di training e li trasforma
X_test_lda = lda.transform(X_test)#proietta i dati di test sugli stessi componenti LDA

#CONFINE DECISIONALE DI RANDOM FOREST CON LDA

rf_with_lda = RandomForestClassifier(max_depth=2, random_state=0)#inizializza il classificatore
rf_with_lda.fit(X_train_lda, y_train)#allena il classificatore

x_min, x_max = X_train_lda[:,0].min() - 1, X_train_lda[:,0].max() + 1
y_min, y_max = X_train_lda[:,1].min() - 1, X_train_lda[:,1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = rf_with_lda.predict(np.c_[xx.ravel(), yy.ravel()]) #predizione sulla griglia per quanto riguarda il confine decisionale
Z = Z.reshape(xx.shape)

plt.figure(figsize=(7,5))
plt.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light) #riempie le regioni decisionali con i colori
plt.scatter(X_train_lda[:,0], X_train_lda[:,1], c=y_train, cmap='rainbow', edgecolors='b')
plt.xlabel('LDA Component 1')
plt.ylabel('LDA Component 2')
plt.title('Random Forest Decision Boundary With LDA')
plt.show()
