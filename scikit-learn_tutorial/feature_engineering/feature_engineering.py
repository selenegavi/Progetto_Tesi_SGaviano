import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import Normalizer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import RobustScaler

df = pd.read_csv('SampleFile.csv')

df = df.select_dtypes(include=np.number)
print(df.head())

#APPLICAZIONE DELL'ABSOLUTE MAXIMUM SCALING
#max_abs = np.max(np.abs(df), axis=0)#Calcola il massimo valore assoluto per ogni colonna

#scaled_df = df / max_abs#divide ogni valore per il massimo assoluto della propria colonna per 
#ridimensionare i dati

#print(scaled_df.head())#mostra le prime righe del dataset ridimensionato


#APPLICAZIONE DEL MIN-MAX SCALING

scaler = MinMaxScaler()#crea un oggetto scaler per il Min-max scaling
scaled_data = scaler.fit_transform(df) #calcola il valore massimo e minimo e ridimensiona il dataset
#tra 0 e 1
scaled_df = pd.DataFrame(scaled_data, columns=df.columns)

print(scaled_df.head())

#NORMALIZZAZIONE


scaler = Normalizer()#Crea un oggetto normalizzatore per scalare i dati
scaled_data = scaler.fit_transform(df)#normalizza ogni riga in modo tale che il suo vettore di lunghezza diventi 1
scaled_df = pd.DataFrame(scaled_data, columns=df.columns)

print(scaled_df.head())

#STANDARDIZZAZIONE

scaler = StandardScaler() #crea un oggetto scalatore per standardizzare i dati
scaled_data = scaler.fit_transform(df) #sottrae la media e divide per la deviazione standard
scaled_df = pd.DataFrame(scaled_data,
                         columns=df.columns)
print(scaled_df.head())

#IMPLEMENTAZIONE DEL ROBUST SCALING

scaler = RobustScaler() #Crea uno scalatore che usa la mediana e IQR per scalare
scaled_data = scaler.fit_transform(df)#Ridimensiona i dati riducendo l'influenza degli outliers
scaled_df = pd.DataFrame(scaled_data,
                         columns=df.columns)
print(scaled_df.head())