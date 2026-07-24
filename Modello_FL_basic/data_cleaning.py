"""Implementiamo il Data Cleaning utilizzando le funzionalità di pandas"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
import matplotlib.pyplot as plt

def outliers_identifier(dataset):
    for (activity, device), group in dataset.groupby(["Activity", "Device"]):
            n_dim= 3
            for i in range(1,n_dim+1):
                mean = group[i].mean() #calcola la media
                print(mean)
                std = group[i].std() #calcola la deviazione standard
                print(std)

                lower_bound = mean - 2 * std #definisce i confini della media +- 2*std per individuare gli outliers
                upper_bound = mean + 2 * std #definisce i confini della media +- 2*std per individuare gli outliers

                print(lower_bound)
                print(upper_bound)

                mask = (group[i] < lower_bound) | (group[i] > upper_bound)

                dataset.loc[group.index[mask], "Is_Outlier"] = True


                print(activity, device,"completato")

    
    return dataset


#Creiamo un dataframe (dfs), in cui riporteremo i dati letti in tutti i file del dataset e aggiungeremo una caratteristica, ovvero 'Activity',
#che preleveremo dal nome del file da cui sono stati estratti i dati
def load_dataset():
    dfs = []

    for root, dirs, files in os.walk("MobiFall_Dataset_v2.0"):
        print(root)
        for file in files:
            if file.endswith(".txt"):
                percorso = os.path.join(root, file)

                start=None

                with open(percorso) as f:
                    lines = f.readlines()
                    for i, line in enumerate(lines):
                        if line.strip() == "@DATA":
                            start = i + 1
                            break
                    
                if start is None:
                    print("Saltato:", percorso)
                    continue

                df  = pd.read_csv(
                    percorso,
                    skiprows=start,
                    header=None,
                    sep=","
                    )
                duplicati = df[0].duplicated().sum()
                df.drop_duplicates(subset=[0],inplace = True)
                print("Sono presenti", duplicati , "timestamp duplicati")
                #df.info()

                

            # Nome della cartella (BSC, WLK, ...)
                activity = os.path.basename(root)
                falls_or_adl = os.path.basename(os.path.dirname(root))
                nome_file = file.replace(".txt", "")

                parti = nome_file.split("_")

                device = parti[1]

                ID_Acquisizione = "_".join(parti[2:])
                """
                dt = df[0].diff().mean()   # differenza media tra due timestamp

                frequenza = 1e9 / dt"""

                df["Device"] = device

                df["Activity"] = activity

                df["Falls_or_ADL"] = falls_or_adl

                df["Is_Outlier"] = False

                df["ID_File"] = ID_Acquisizione
                
                dfs.append(df)
               

    
#Creiamo un dataframe chiamato dataset, derivante dalla concatenazione dei singoli df, che vanno a creare dfs, ma in questo dataframe gli indici saranno continui
    dataset = pd.concat(dfs, ignore_index=True)
    print(dataset)
    return dataset

def frequency_calculator(dataset):
    results=[]
    for (activity, device, id_file ), group in dataset.groupby(["Activity", "Device", "ID_File"]):
        dt = group[0].diff().dropna()

        f = 1e9 / dt

        results.append({
            "Activity" : activity,
            "Device" : device,
            "ID_File": id_file,
            "F_min": f.min(),
            "F_mean": f.mean(),
            "F_max": f.max()
        })
    freq_df = pd.DataFrame(results)
    return freq_df

dataset = load_dataset()
frequency = frequency_calculator(dataset)
print(frequency.groupby("Device")["F_mean"].agg(["mean", "min", "max"]))
print(frequency)

print("Qui trovi i duplicati\n"
      ,dataset.duplicated()) #restituisce una serie di booleani che indica le righe duplicate

print("Qui ti diciamo il numero di righe, di colonne e i valori mancanti, il tipo di dato ecc",dataset.info()) #mostra il numero di righe, di colonne, tipi di dato, valori mancanti, memoria usata ecc.---> ti permette di vedere la struttura e i tipi di dato
print(dataset.head()) #mostra le prime righe del dataset

#Le righe qua sotto sono commentate perché i dati sono tutti in formato numerico
cat_col = [col for col in dataset.columns if dataset[col].dtype == 'str'] #l'object type è generalmente utilizzato per il testo o per dati categorici
num_col = [col for col in dataset.columns if dataset[col].dtype != 'str'] #riporta tutti i dati numerici

print('Categorical columns:', cat_col) 
print('Numerical columns:', num_col)

print("Qui ci sono i valori unici delle colonne\n", dataset[cat_col].nunique()) #restituisce il conto dei valori unici nella colonna

print("Qui si sommano i valori mancanti tra le colonne, li si normalizzano e si moltiplicano per 100\n", round((dataset.isnull().sum()/dataset.shape[0])*100,2)) #.isnull() individua i valori mancanti, restituendo un dataframe di booleani. 
#Somma i valori mancanti tra le colonne, li normalizza su tutte le righe e moltiplica per 100
"""
df1 = df.drop(columns=['Name', 'Ticket', 'Cabin']) #df.drop(columns=[])---> elimina delle specifiche colonne dal DataFrame
"""

#dataset[colonnainteressata] = dataset[colonnainteressata].fillna(dataset[colonnainteressata].mean()) #fillna()----> riempie i valori mancanti con valori specificati



#INDIVIDUAZIONE DEGLI OUTLIERS E INSERIMENTO FLAG.
dataset = outliers_identifier(dataset)
print(dataset)
print(dataset[dataset["Is_Outlier"] == True])
print(len(dataset[dataset["Is_Outlier"]==True]))

#ELIMINAZIONE DI EVENTUALI RIGHE IN CUI MANCANO DEI VALORI E IN CUI SONO PRESENTI DEI TIMESTAMP DUPLICATI
print("I timestamp delle righe con valori mancanti sono", dataset.loc[dataset.isnull().any(axis=1),0])
print("Il totale di righe che contengono valori mancanti sono\n", dataset.isnull().sum())


#dataset.dropna(inplace=True) #elimina le righe in cui QUALSIASI COLONNA ha dei valori mancanti

#DETERMINIAMO LA PERCENTUALE DI CADUTE VS NON CADUTE NEL DATASET
print(len(dataset))
percentuale_cadute = (dataset['Falls_or_ADL']== 'FALLS').sum()/len(dataset)*100
print("La percentuale delle cadute su tutto il dataset è ", percentuale_cadute, "%")
percentuale_adl= (dataset['Falls_or_ADL']== 'ADL').sum()/len(dataset)*100
print("La percentuale delle non cadute su tutto il dataset è ", percentuale_adl, "%")
"""
#DIVIDIAMO IL DATASET IN FINESTRE TEMPORALI (WINDOWING)
num_dup = dataset.duplicated(subset=[0, "Device", "Activity", "ID_File"]).sum()
print(num_dup)
duplicati = dataset[dataset.duplicated(subset=[0, "Device", "Activity", "ID_File"], keep=False)]
print(duplicati.sort_values([0, "Device", "Activity", "ID_File"]))


pivot = dataset.pivot(
    index=["Activity",0, "ID_File", "Falls_or_ADL", "Is_Outlier"],          # Timestamp
    columns="Device",
    values=[1, 2, 3]
)
print(pivot)"""

"""

X = df3[['Pclass','Sex','Age', 'SibSp','Parch','Fare','Embarked']] #separiamo le feature indipendenti
Y = df3['Survived'] #dai valori target

scaler = MinMaxScaler(feature_range=(0, 1)) #trasforma i valori delle features a valori che appartengono a un range specifico
#preserva la distribuzione originale e assicura che il valore minimo venga mappato a 0 e il massimo a 1

num_col_ = [col for col in X.columns if X[col].dtype != 'str']
x1 = X
x1[num_col_] = scaler.fit_transform(x1[num_col_])
print(x1.head())"""