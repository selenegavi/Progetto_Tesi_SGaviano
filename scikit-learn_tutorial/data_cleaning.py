import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('Titanic-Dataset.csv')
df.info() #mostra il numero di righe, di colonne, tipi di dato, valori mancanti, memoria usata ecc.---> ti permette di vedere la struttura e i tipi di dato
df.head() #mostra le prime righe del dataset
df.duplicated() #restituisce una serie di booleani che indica le righe duplicate
cat_col = [col for col in df.columns if df[col].dtype == 'str'] #l'object type è generalmente utilizzato per il testo o per dati categorici
num_col = [col for col in df.columns if df[col].dtype != 'str'] #riporta tutti i dati numerici

print('Categorical columns:', cat_col) 
print('Numerical columns:', num_col)

print(df[cat_col].nunique()) #restituisce il conto dei valori unici nella colonna
print(round((df.isnull().sum()/df.shape[0])*100,2)) #.isnull() individua i valori mancanti, restituendo un dataframe di booleani. 
#Somma i valori mancanti tra le colonne, li normalizza su tutte le righe e moltiplica per 100
df1 = df.drop(columns=['Name', 'Ticket', 'Cabin']) #df.drop(columns=[])---> elimina delle specifiche colonne dal DataFrame
df1.dropna(subset=['Embarked'], inplace=True) #df.dropna(subset=[])--->elimina le righe in cui colonne specificate hanno dei valori mancanti
df1['Age'] = df1['Age'].fillna(df1['Age'].mean()) #fillna()----> riempie i valori mancanti con valori specificati
import matplotlib.pyplot as plt

plt.boxplot(df1['Age'], vert=False) #mostra la distribuzione dei dati, mettendo in risalto la mediana, i quartili e gli outliers
plt.ylabel('Variable')
plt.xlabel('Age')
plt.title('Box Plot')
plt.show() #mostra il plot

mean = df1['Age'].mean() #calcola la media
std = df1['Age'].std() #calcola la deviazione standard

lower_bound = mean - 2 * std #definisce i confini della media +- 2*std per individuare gli outliers
upper_bound = mean + 2 * std #definisce i confini della media +- 2*std per individuare gli outliers

df2 = df1[(df1['Age'] >= lower_bound) & (df1['Age'] <= upper_bound)] #filtra le righe del Dataframe con i confini usando un'indicizzazione booleana

df3 = df2.fillna(df2['Age'].mean()) #reimputa i dati mancanti sui dati filtrati
df3.isnull().sum()

mean = df3['Age'].mean()#calcola la media dei valori nella colonna 'Age' di df3
std = df3['Age'].std() #calcola la deviazione standard nella colonna 'Age' di df3

lower_bound = mean - 2 * std #calcola nuovamente i confini inferiore
upper_bound = mean + 2 * std #e superiore per individuare gli outliers

print('Lower Bound :', lower_bound)
print('Upper Bound :', upper_bound)

df4 = df3[(df3['Age'] >= lower_bound) & (df3['Age'] <= upper_bound)] #crea un nuovo dataframe df4 che elimina gli outliers, salvandovi solo i dati che
#rientrano tra il confine inferiore e quello superiore

X = df3[['Pclass','Sex','Age', 'SibSp','Parch','Fare','Embarked']] #separiamo le feature indipendenti
Y = df3['Survived'] #dai valori target

scaler = MinMaxScaler(feature_range=(0, 1)) #trasforma i valori delle features a valori che appartengono a un range specifico
#preserva la distribuzione originale e assicura che il valore minimo venga mappato a 0 e il massimo a 1

num_col_ = [col for col in X.columns if X[col].dtype != 'str']
x1 = X
x1[num_col_] = scaler.fit_transform(x1[num_col_])
print(x1.head())