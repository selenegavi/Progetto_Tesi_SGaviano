import numpy as np
import pandas as pd
import seaborn as sn
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml


#VIENE CARICATO IL DATASET MNIST DENTRO UN DATAFRAME PANDAS
#MNIST DATASET---> Contiene 10 classi, una per ciascuna delle 10 cifre diverse utilizzate in matematica
 
mnist = fetch_openml('mnist_784', version=1)

d = mnist.data  
l = mnist.target  

df = pd.DataFrame(d)
df['label'] = l  

print(df.head(4))

#Prima di applicare l'algoritmo t-SNE dobbiamo standardizzare i dati, poiché t-SNE è un algoritmo
#molto complesso che utilizza alcuni metodi non lineari


X = df.drop('label', axis=1)
standardized_data = StandardScaler().fit_transform(X)

print(standardized_data.shape) 

#RIDUCIAMO LA DIMENSIONE DELLE 784 COLONNE DI DATI A DUE DIMENSIONI, IN MODO
#TALE DA POTER CREARE UNO SCATTERPLOT

data_1000 = standardized_data[0:1000, :] #features
labels_1000 = l[0:1000] #target, l rappresenta le etichette delle classi

model = TSNE(n_components = 2, random_state = 0) #crea un oggetto che contiene l'algoritmo t-SNE

tsne_data = model.fit_transform(data_1000) #prende i dati ad alta dimensionalità e li trasforma in dati in  2D

tsne_data = np.vstack((tsne_data.T, labels_1000)).T #traspone la tabella, aggiunge la label come terza riga e ritraspone
tsne_df = pd.DataFrame(data = tsne_data,#crea un dataFrame con 3 colonne (coordinate 2D + classe associata)
     columns =("Dim_1", "Dim_2", "label"))

sn.scatterplot(data=tsne_df, x='Dim_1', y='Dim_2', #realizza uno scatterplot prendendo le coordinate che rappresentano le colonne delle dimensioni
               hue='label', palette="bright") #da il colore in base alla classe e prende la palette 'bright' che rappresenta colori vivaci
plt.show()
