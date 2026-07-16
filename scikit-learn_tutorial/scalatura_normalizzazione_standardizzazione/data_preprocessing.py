import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('diabetes.csv')
print(df.head())

df.info() #stampa un riassunto includendo il conto delle entrate non nulle e i tipi di dato di ogni colonna
print(df.isnull().sum()) #restituisce il numero dei valori mancanti per ogni colonna

df.describe() #calcola il conto, la media, la deviazione standard, min/max e quartili per le colonne numeriche

fig, axs = plt.subplots(len(df.columns), 1, figsize=(7, 18), dpi=95)
for i, col in enumerate(df.columns):
    axs[i].boxplot(df[col], vert=False) #visualizza il modo in cui i dati sono dispersi e individua gli outliers usando il boxplot di mathplotlib
    axs[i].set_ylabel(col)
plt.tight_layout()
plt.show()

#IQR = Q3 (75th percentile) – Q1 (25th percentile)---> INTERQUARTILE, si tratta di una misura statistica dello spread dei dati
#l'iqr contiene il 50% dei dati, cioè la parte centrale della distribuzione--> ignora gli outliers estremi, misura la
#dispersione "robusta", funziona bene con distribuzioni asimmetriche
#usa solo i dati centrali ed è più stabile e più affidabile in molti casi
#Q1 è il valore sotto il quale si trova il 25% dei dati
#Q3 è il valore sotto il quale si trova il 75% dei dati

q1, q3 = np.percentile(df['Insulin'], [25, 75]) #----> si inserisce la colonna su cui deve essere calcolato il confine superiore
#e inferiore e si interiscono 
iqr = q3 - q1 
lower = q1 - 1.5 * iqr #tutti i valori che stanno fuori da questo range
upper = q3 + 1.5 * iqr #upper-lower ---> sono outliers
clean_df = df[(df['Insulin'] >= lower) & (df['Insulin'] <= upper)] #elimina i valori che stanno fuori dal range individuato da upper e lower
#Filtra dunque i dati in modo tale da tenere solo quelli che stanno all'interno dei confini individuati

#Capire le relazioni tra le caratteristiche e le variabili target. Le correlazioni
#aiutano a misurare l'importanza delle caratteristiche

corr = df.corr() #Calcola i coefficienti di correlazione a coppie tra le colonne
plt.figure(dpi=130)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm') #la heatmap creata attraverso seaborn visualizza chiaramente una matrice di correlazione
plt.show()

print(corr['Outcome'].sort_values(ascending=False))#Ordina le correlazioni e evidenzia le caratteristiche maggiormente correlate
#al target

#CONTROLLARE SE LE CLASSI TARGET SONON BILANCIATE, INFLUENZANDO IL MODELLO E LA VALUTAZIONE

plt.pie(clean_df['Outcome'].value_counts(), #Crea un piechart per visualizzare le proporzioni di ogni classe nella variabile target "Outcome"
        labels=['Diabetes', 'Not Diabetes'],
        autopct='%.f%%', shadow=True)
plt.title('Outcome Proportionality')       
plt.show()

#PREPARARE SEPARATAMENTE LE VARIABILI INDIPENDENTI E LE VARIABILI DIPENDENTI PER LA MODELLAZIONE

X = df.drop(columns=['Outcome'])#elimina la colonna target dalle caratteristiche
y = df['Outcome'] #seleziona la colonna target

#SCALATURA DELLE CARATTERISTICHE: NORMALIZZAZIONE E STANDARDIZZAZIONE
#NORMALIZZAZIONE
#Scala le caratteristiche a un comune range di distribuzione, importante per alcuni algoritmi di 
#ML molto sensibili alla grandezza delle caratteristiche
scaler = MinMaxScaler()#ridimensione le caratteristiche tra 0 e 1, buono per algoritmi come k-NN e reti neurali---> di sklearn
X_normalized = scaler.fit_transform(X)#impara i minimi e i massimi tra i dati e applica la scalatura
print(X_normalized[:5])

#STANDARDIZZAZIONE
#Trasforma le caratteristiche in modo tale che abbiano media = 0 e deviazione standard = 1, utile per caratteristiche
#normalmente distribuite ---> seguono una distribuzione normale o gaussiana 
scaler = StandardScaler()
X_standardized = scaler.fit_transform(X)
print(X_standardized[:5])
