import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings as wr
wr.filterwarnings('ignore')

#LEGGERE IL DATASET

df = pd.read_csv("WineQT.csv")
print(df.head())

#ANALIZZARE I DATI

print(df.shape) #Utilizzata per analizzare il capire il numero delle righe e colonne nel dataset
#Ci permette di avere una panoramica della dimensione del dataset e della struttura

print(df.info()) #La funzione aiuta a capire il dataset mostrando il numero di entrate in ogni colonna, dito di data, 
#Se ci sono dati mancanti e quanta memoria usa il dataset

print(df.describe().T)#Fornisce un riassunto statistico del dataFrame mostrando valore come 
#il numero di entrate, la media, la deviazione standard, il minimo e il quartile per ogni colonna numerica

df.columns.tolist() #Converte i nomi delle colonne del dataFrame in una lista Python 
#rendendo più facile l'accesso e la manipolazione dei nomi delle colonne

#CONTROLLARE I VALORI MANCANTI

print(df.isnull().sum()) #Controlla i valori mancanti per ciascuna colonna e restituisce il valore totale
#dei valori nulli aiutandoci a identificare alcune lacune nei nostri dati

#CONTROLLARE SE CI SONO VALORI DOPPI

print(df.duplicated().sum())#Restituisce il numero di righe doppie nel dataset

#ANALISI UNIVARIABILE

quality_counts = df['quality'].value_counts() #viene utilizzato un barchar per valutare il count del vino con la 
#sua qualità

plt.figure(figsize=(8, 6))
plt.bar(quality_counts.index, quality_counts, color='deeppink')
plt.title('Count Plot of Quality')
plt.xlabel('Quality')
plt.ylabel('Count')
plt.show()

sns.set_style("darkgrid")

#Vengono utilizzati i grafici di intensità del Kernel per visualizzare la distribuzione dei dati e 
#identificare patterns come l'asimmetria e la densità
#Grafici di intensità del Kernel --> Istogramma + linea continua

numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns

plt.figure(figsize=(14, len(numerical_columns)*3)) #Crea una figura grande la cui altezza varia in base al numero
#di features, perché verranno disegnati molti grafici, uno per ogni feature numerica
for idx, feature in enumerate(numerical_columns, 1):
    plt.subplot(len(numerical_columns), 2, idx)#Divide la figura in una griglia, il formato dentro le parentesi è: righe, colonne, posizione
    sns.histplot(df[feature], kde=True)#Crea la curva di Kernel
    plt.title(f"{feature} | Skewness: {round(df[feature].skew(), 2)}")

plt.tight_layout()
plt.show()

#SI UTILIZZA LO SWARM PLOT PER VISUALIZZARE GLI OUTLIER PRESENTI NEI DATI
#I punti isolati all'interno di questo grafico sono gli outliers, che vengono messi in evidenza come dati irregolari del dataset
plt.figure(figsize=(10, 8))

sns.swarmplot(x="quality", y="alcohol", data=df, palette='viridis')#Prende in considerazione le colonne dell'alcohol e della qualità

plt.title('Swarm Plot for Quality and Alcohol')
plt.xlabel('Quality')
plt.ylabel('Alcohol')
plt.show()


#ANALISI BIVARIATA

#Si utilizza un Pair Plot per mostrare la distribuzione delle singole variabili
#Nella diagonale troviamo gli istogrammi che mostrano la distribuzione delle singole variabili
#Negli scatterplot del triangolo inferiore troviamo le relazioni tra le coppie di variabili
#Se gli scatterplot sotto e sopra la diagonale sono immagini speculari, questo indica una simmetria
#Gli istogrammi più centrali rappresentano la posizione del picco
#L'asimmetria si trova osservando se l'istogramma è simmetrico o asimmetrico, verso la  sinistra o verso la destra

sns.set_palette("Pastel1")

plt.figure(figsize=(10, 6))

sns.pairplot(df)

plt.suptitle('Pair Plot for DataFrame')
plt.show()

#VIOLIN PLOT
#Se la larghezza è maggiore, mostra alta densità suggerendo che ci siano più dati in quella posizione
#I plot simmetrici mostrano una distribuzione equilibrata
#Picchi o rigonfiamenti indicano un valore molto comune nella distribuzione
#Le code lunghe indicano una grande variabilità
#La linea della mediana è la linea media dentro il violino. Aiuta a capire le tendenze centrali.
df['quality'] = df['quality'].astype(str)  

plt.figure(figsize=(10, 8))

sns.violinplot(x="quality", y="alcohol", data=df, palette={ #esaminiamo la relazione tra alcohol e quality
               '3': 'lightcoral', '4': 'lightblue', '5': 'lightgreen', '6': 'gold', '7': 'lightskyblue', '8': 'lightpink'}, alpha=0.7)

plt.title('Violin Plot for Quality and Alcohol')
plt.xlabel('Quality')
plt.ylabel('Alcohol')
plt.show()

#BOXPLOT
#La linea mediana nel box indica la tendenza centrale
#I baffi escono dal box verso il più piccolo e il più alto valore entro un intervallo specificato
#I punti singoli oltre i baffi rappresentano gli outliers
#Un box compatto mostrsa bassa variabilità mentre un box allungato mostra alta variabilità
sns.boxplot(x='quality', y='alcohol', data=df)
plt.show()

#ANALISI MULTIVARIATA
#MATRICE DI CORRELAZIONE
#I colori più scuri significano forte correlazione, mentre quelli più chiari rappresentano
#una correlazione più debole

plt.figure(figsize=(15, 10))

sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='Pastel2', linewidths=2)

plt.title('Correlation Heatmap')
plt.show()

