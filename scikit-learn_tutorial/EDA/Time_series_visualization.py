import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import adfuller

#CARICAMENTO DEL DATASET

df = pd.read_csv("stock_data.csv", #utilizziamo il parametro parse_dates per convertire le colonne Date  
                 parse_dates=True, #nel formato DatetimeIndex---> In pandas è un indice del DataFrame basato su date e orari
                 index_col="Date")
print(df.head())

#PULIZIA DEI DATI

df.drop(columns='Unnamed: 0', inplace =True) #Eliminiamo dal dataset le colonne che non sono importanti per la nostra visualizzazione
print(df.head())

#STAMPA DEI PREZZI AZIONARI ELEVATI
#Stampa i prezzi elevati nel tempo usando il datetime index sull'asse delle x
sns.set(style="whitegrid") 

plt.figure(figsize=(12, 6))
sns.lineplot(data=df, x=df.index, y='High', label='High Price', color='blue')

plt.xlabel('Date')
plt.ylabel('High')
plt.title('Share Highest Price Over Time')

plt.show()

#RICAMPIONAMENTO DEI DATI
#Il metodo del ricampionamento ci fornisce una visione più chiara dei trends e dei patterns quando abbiamo a che fare
#con dati giornalieri
df_resampled = df.resample('ME').mean(numeric_only=True) #calcola la media delle colonne numeriche per ogni mese e ricampiona con frequenza mensile

sns.set(style="whitegrid") 

plt.figure(figsize=(12, 6))  
sns.lineplot(data=df_resampled, x=df_resampled.index, y='High', label='Month Wise Average High Price', color='blue')

plt.xlabel('Date (Monthly)')
plt.ylabel('High')
plt.title('Monthly Resampling Highest Price Over Time')

plt.show()

#INDIVIDUARE LA STAGIONALITA' CON L'AUTOCORRELAZIONE
#Picchi a intervalli regolari nel plot ACF (quindi la funzione che stiamo utilizzando per l'autocorrelazione) suggeriscono la presenza
#di stagionalità
#Come si legge il grafico?
#---> Se ci sono barre alte positive abbiamo una forte somiglianza con il passato
#---> Se ci sono barre vicino allo 0 c'è poca relazione temporale
#---> Se le barre sono negative l'andamento è opposto rispetto al passato

if 'Date' not in df.columns: #Questa parte del codice controlla che le colonne Date non siano già state indicizzate, per evitare errori nell'indicizzare colonne che
    print("'Date' is already the index or not present in the DataFrame.")#sono già state indicizzate e quindi risultano non esistere più
else:
    df.set_index('Date', inplace=True)
#In pandas l'indice e le colonne sono due strutture separate, indicizzandola pandas la usa come etichetta della riga e smette di essere una colonna normale
plt.figure(figsize=(12, 6))
plot_acf(df['High'], lags=40)
plt.xlabel('Lag')
plt.ylabel('Autocorrelation')
plt.title('Autocorrelation Function (ACF) Plot')
plt.show()

#TESTARE LA STAZIONARIETA' CON ADF TEST
#L'ADF Test è un test statistico utilizzato nelle serie temporali per verificare se una serie è stazionaria oppure no
#Se abbiamo una null hypotesis vuol dire che la serie non è stazionaria, perché è presente una unit root
#In caso contrario la serie è stazionaria
#Unit root----> Significa che il sistema "cammina a caso"(ogni passo dipende dal precedente ma con una variazione casuale)---> abbiamo una varianza crescente, non esiste una media stabile---> serie non stazionaria
#Unit root---> è una caratteristica di una serie temporale in cui gli shock hanno effetti permanenti, rendendo la serie non stazionaria e simile a una random walk
#Come interpretare i risultati?
# p_value:
#----> piccolo: p < 0.05 ---> serie probabilmente stazionaria
#----> grande: p > 0.05 ---> serie probabilmente non stazionaria
#I risultati ci suggeriscono che può essere necessaria la differenziazione o altri tipi di trasformazione
#prima di applicare determinati modelli di serie temporali

from statsmodels.tsa.stattools import adfuller

result = adfuller(df['High'])
print('ADF Statistic:', result[0])
print('p-value:', result[1])
print('Critical Values:', result[4])

#DIFFERENZIAZIONE PER OTTENERE STAZIONARIETA'
#Comprende sottrarre l'osservazione precedente all'osservazione corrente per eliminare trends e stagionalità
df['high_diff'] = df['High'].diff()#Aiuta a calcolare la differenza tra valori consecutivi nella colonna High.
#Trasforma la serie temporale in una nuova serie che rappresenta la differenza tra osservazioni consecutive

plt.figure(figsize=(12, 6))
plt.plot(df['High'], label='Original High', color='blue')
plt.plot(df['high_diff'], label='Differenced High', linestyle='--', color='green')
plt.legend()
plt.title('Original vs Differenced High')
plt.show()

#SMUSSARE I DATI CON LA MEDIA MOBILE
#Si riducono le oscillazioni rumorose dei dati per mettere in evidenza il trend o il comportamento
#generale

window_size = 120 #Grandezza della finestra
df['high_smoothed'] = df['High'].rolling(window=window_size).mean()

plt.figure(figsize=(12, 6))

plt.plot(df['High'], label='Original High', color='blue')
plt.plot(df['high_smoothed'], label=f'Moving Average (Window={window_size})', linestyle='--', color='orange')

plt.xlabel('Date')
plt.ylabel('High')
plt.title('Original vs Moving Average')
plt.legend()
plt.show()

#DATI ORIGINALI VS DATI DIFFERENZIATI
#Il primo valore è un NaN value perché non abbiamo dati precedenti per calcolare la differenza
df_combined = pd.concat([df['High'], df['high_diff']], axis=1)

print(df_combined.head())

#Eliminiamo il valore nullo uscito fuori

df.dropna(subset=['high_diff'], inplace=True)
print(df['high_diff'].head())

#RICONDUCIAMO L'ADF TEST
#Il p-value è sceso sotto i 0.05, dunque la nostra serie temporale è ora stazionaria

result = adfuller(df['high_diff'])
print('ADF Statistic:', result[0])
print('p-value:', result[1])
print('Critical Values:', result[4])