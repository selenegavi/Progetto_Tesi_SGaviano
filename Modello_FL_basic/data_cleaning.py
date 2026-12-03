"""Implementiamo il Data Cleaning utilizzando le funzionalità di pandas"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
import matplotlib.pyplot as plt
from scipy.stats import hmean 
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, classification_report



def extract_features(window):
    features = {}
    for col in [1,2,3]:
        features[f"{col}_mean"] = window[col].mean()
        features[f"{col}_std"] = window[col].std()
        features[f"{col}_variance"] = window[col].var()
        features[f"{col}_median"] = window[col].median()
        features[f"{col}_min"] = window[col].min()
        features[f"{col}_max"] = window[col].max()
        features[f"{col}_90th_percentile"] = window[col].quantile(0.9)
        #features[f"{col}_harmonic_mean"] = hmean(window[col])
        features[f"{col}_signal_energy"] = (window[col]**2).sum()

    features["cov_xy"] = window[1].cov(window[2])
    features["cov_xz"] = window[1].cov(window[3])
    features["cov_yz"] = window[2].cov(window[3])

    features["corr_xy"] = window[1].corr(window[2])
    features["corr_xz"] = window[1].corr(window[3])
    features["corr_yz"] = window[2].corr(window[3])
    """
    for (activity, device, id_file,subj, fallsoradl, isoutlier), group in window.groupby(["Activity", "Device", "ID_File", "Subj", "FALLS_or_ADL", "Is_Outlier"]):

        features["Activity"] = activity
        features["Device"] = device
        features["ID_File"] = id_file 
        features["Subj"] = subj
        features["FALLS_or_ADL"] = fallsoradl
        features["Is_Outlier"] = fallsoradl"""

    return features
    
"""Crea delle finestre temporali parzialmente sovrapposte (secondo il valore impostato di overlap)"""
def create_windows(group,window_sizens, overlap_ns):
    windows= []
    start = group[0].min()
    end = group[0].max()

    while start + window_sizens <= end:

        window = group[(group[0] >= start) & (group[0] < start + window_sizens)]

        windows.append(window)

        start += overlap_ns

    return windows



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

                #print(lower_bound)
                #print(upper_bound)

                mask = (group[i] < lower_bound) | (group[i] > upper_bound)

                dataset.loc[group.index[mask], "Is_Outlier"] = True


                #print(activity, device,"completato")

    
    return dataset


#Creiamo un dataframe (dfs), in cui riporteremo i dati letti in tutti i file del dataset e aggiungeremo una caratteristica, ovvero 'Activity',
#che preleveremo dal nome del file da cui sono stati estratti i dati

def frequency_calculator(dataset):
    results=[]
    for (activity, device, id_file ), group in dataset.groupby(["Activity", "Device", "ID_File"]):
        dt = group[0].diff().dropna()
        print((dt < 5).mean()*100)#individua la percentuale di intervalli tra una misurazione e l'altra inferiore a 5ms
        std_periodo = dt.std()/1e6

        f = 1e9 / dt

        results.append({
            "Activity" : activity,
            "Device" : device,
            "ID_File": id_file,
            "F_min": f.min(),
            "F_mean": f.mean(),
            "F_max": f.max(),
            "Std_periodo": std_periodo,
            "Percentuale_minore_5ms": ((dt/1e6) < 5).mean()*100,
            "Percentuale_minore_11ms": ((dt/1e6)< 11).mean()*100,
        })
    freq_df = pd.DataFrame(results)
    return freq_df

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
                subj = os.path.basename(os.path.dirname(os.path.dirname(root)))
                nome_file = file.replace(".txt", "")

                parti = nome_file.split("_")

                device = parti[1]

                ID_Acquisizione = "_".join(parti[2:])
                """
                dt = df[0].diff().mean()   # differenza media tra due timestamp

                frequenza = 1e9 / dt"""

                df["Device"] = device

                df["Activity"] = activity

                df["FALLS_or_ADL"] = falls_or_adl

                df["Is_Outlier"] = False

                df["ID_File"] = ID_Acquisizione

                df["Subj"] = subj
                
                dfs.append(df)
               

    
#Creiamo un dataframe chiamato dataset, derivante dalla concatenazione dei singoli df, che vanno a creare dfs, ma in questo dataframe gli indici saranno continui
    dataset = pd.concat(dfs, ignore_index=True)
    print(dataset)
    return dataset



dataset = load_dataset()

#QUESTI RIPORTATI QUA SOTTO SONO DEI CHECK CHE SONO STATI EFFETTUATI SUL DATASET IN GENERALE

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

frequency = frequency_calculator(dataset)
#frequency_std = frequency[frequency["Std_periodo"] > 0.4].sort_values("Std_periodo", ascending=False)
print(frequency.groupby("Device")["F_mean"].agg(["mean", "min", "max"]))
#print(frequency_std.groupby("Device")["F_mean"].agg(["mean", "min", "max"]))
print(frequency)
#print("I file che riportano la deviazione standard del periodo anomala sono: ",len(frequency_std), "\n", frequency_std)

#INDIVIDUAZIONE DEGLI OUTLIERS E INSERIMENTO FLAG.
dataset = outliers_identifier(dataset)
print(dataset)
print(dataset[dataset["Is_Outlier"] == True])
print(len(dataset[dataset["Is_Outlier"]==True]))

#ELIMINAZIONE DI EVENTUALI RIGHE IN CUI MANCANO DEI VALORI E IN CUI SONO PRESENTI DEI TIMESTAMP DUPLICATI
print("I timestamp delle righe con valori mancanti sono", dataset.loc[dataset.isnull().any(axis=1),0])
print("Il totale di righe che contengono valori mancanti sono\n", dataset.isnull().sum())

#DETERMINIAMO LA PERCENTUALE DI CADUTE VS NON CADUTE NEL DATASET
print(len(dataset))
percentuale_cadute = (dataset['FALLS_or_ADL']== 'FALLS').sum()/len(dataset)*100
print("La percentuale delle cadute su tutto il dataset è ", percentuale_cadute, "%")
percentuale_adl= (dataset['FALLS_or_ADL']== 'ADL').sum()/len(dataset)*100
print("La percentuale delle non cadute su tutto il dataset è ", percentuale_adl, "%")

#WINDOWING DEL DATASET

all_features = []
windows = []
for (activity, id_file, subj, falls_or_adl), group in dataset.groupby(["Activity", "ID_File", "Subj", "FALLS_or_ADL"]):
    windows = create_windows(
        group,
        window_sizens = 2000000000,
        overlap_ns = 1000000000
    )
    
    for window in windows:
        row={}
        for device, device_group in window.groupby("Device"):
            features = extract_features(device_group)
            for key, value in features.items():
                row[f"{device}_{key}"] = value

        row["Activity"] = activity
        row["ID_File"] = id_file 
        row["Subj"] = subj
        row["FALLS_or_ADL"] = falls_or_adl
        all_features.append(row)

features_df = pd.DataFrame(all_features)
#features_df.to_csv("features_dataset_complete.csv", index=False)
#CHECK PER EVIDENZIARE LA PRESENZA DI VALORI MANCANTI ALL'INTERNO DELLE FINESTRE 
print(features_df.isna().sum().sort_values(ascending=False))
nan_files = (
    features_df[features_df.isna().any(axis=1)]
    .groupby(["ID_File", "Activity", "FALLS_or_ADL"])
    .size()
    .sort_values(ascending=False)
)

print("NaN per file: \n", nan_files)
print(features_df.head())
print(features_df.shape)



#ELIMINAZIONE DELLE RIGHE DEI FACENTI RIFERIMENTO A FINESTRE CON DATI APPARTENENTI A SOGGETTI CHE HANNO SOLO FALLS

feature_df_notonlyfalls = features_df[~features_df["Subj"].isin(["sub1", "sub6", "sub12", "sub13", "sub14", "sub15", "sub16", "sub17", "sub18", "sub19", "sub20", "sub21", "sub29", "sub30", "sub31" ])]
print("Questo è il dataframe senza le righe dei soggetti che hanno solo cadute \n", feature_df_notonlyfalls[["acc_1_mean","Subj"]])

#SALVIAMO LE FEATURES CALCOLATE

feature_df_notonlyfalls.to_csv("feature_notonlyfalls.csv", index=False)

counting_windows = features_df.groupby("Subj")["FALLS_or_ADL"].value_counts().unstack(fill_value=0)



#dataset.dropna(inplace=True) #elimina le righe in cui QUALSIASI COLONNA ha dei valori mancanti


#DIVISIONE DEI DATI DI TRAIN E DATI DI TEST

#QUESTA PARTE E' STATA COMMENTATA PERCHE' ABBIAMO DECISO DI UTILIZZARE SOLO UN SOTTOINSIEME DEL DATASET PER I NOSTRI ESPERIMENTI

X = features_df.drop(columns = ["FALLS_or_ADL","Activity", "Subj"])
Y = features_df["FALLS_or_ADL"]
print("Totale NaN in X:", X.isna().sum().sum())
print("Totale NaN in Y:", Y.isna().sum().sum())
print(features_df["FALLS_or_ADL"].value_counts(),"\n")
print(X.value_counts())
print(Y.value_counts())

groups= features_df["Subj"]
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.3,
    random_state=99
)
#GROUPSHUFFLESPLIT CI FORNISCE SOLO GLI INDICI DELLE RIGHE DEL DATAFRAME DA INSIERIRE NEL DATAFRAME DI TRAIN E DI TEST

train_idx, test_idx = next(
    gss.split(X, Y, groups=groups)
)
#SIAMO POI NOI A DOVER DIRE A PANDAS DI PRENDERE QUELLE RIGHE DEL DATAFRAME X E Y PER IL TEST E TRAIN 

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = Y.iloc[train_idx]
y_test = Y.iloc[test_idx]

#DETERMINAZIONE DELLA COMPOSIZIONE DEI DATAFRAME DI TRAINING E DI TEST, VEDREMO CHE SOGGETTI FINISCONO NEI DATAFRAME DI TEST E QUALI IN QUELLI DI TRAIN

soggetti_train =  features_df.iloc[train_idx]["Subj"].unique()
soggetti_test = features_df.iloc[test_idx]["Subj"].unique()


"""
#ALLENAMENTO DI ISOLATION FOREST. PRENDIAMO SOLO I DATI RELATIVI ALLE ATTVIITA' QUOTIDIANE PER INDIVIDUARE LE ANOMALIE RISPETTO A QUESTI (LE CADUTE)

if_classifier = IsolationForest(n_estimators = 100, random_state= 42)
if_classifier.fit(X_train[y_train == "ADL"])

#SI EFFETTUA LA PREDIZIONE SUI DATI DI TEST

y_predif = if_classifier.predict(X_test)
y_predif = np.where(y_predif == -1, "FALLS", "ADL")
print("Distribuzione y_test:")
print(y_test.value_counts())

print("Distribuzione predizioni:")
print(pd.Series(y_predif).value_counts())

#SI CONTROLLA L'ACCURATEZZA DEL MODELLO E SI STAMPANO I RISULTATI DEL CAMPIONE DI PREDIZIONE

accuracy_if = accuracy_score(y_test, y_predif)
classification_rep_if = classification_report(y_test, y_predif)

print(f"Accuracy: {accuracy_if:.2f}")
print("\nClassification Report:\n", classification_rep_if)

#Y= pd.get_dummies(Y, columns=['FALLS_or_ADL'], prefix='FALLS_or_ADL')
#X_train, X_test, y_train, y_test = train_test_split(
    #X, Y, test_size=0.3, random_state = 99, stratify = Y)

#ALLENAMENTO DI UN CLASSIFICATORE RANDOM FOREST

rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)

#SI EFFETTUA LA PREDIZIONE SUI DATI DI TEST

y_pred = rf_classifier.predict(X_test)

#SI CONTROLLA L'ACCURATEZZA DEL MODELLO E SI STAMPANO I RISULTATI DEL CAMPIONE DI PREDIZIONE

accuracy_rf = accuracy_score(y_test, y_pred)
classification_rep_rf = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy_rf:.2f}")
print("\nClassification Report:\n", classification_rep_rf)
"""
#IL NOSTRO OBIETTIVO ORA è ALLENARE I MODELLI CON UN DATAFRAME CHE ESCLUDE I SOGGETTI CHE HANNO EFFETTUATO SOLO CADUTE


#DIVISIONE DEI DATI DI TRAIN E DATI DI TEST

X = feature_df_notonlyfalls.drop(columns = ["FALLS_or_ADL","Activity", "Subj"])
Y = feature_df_notonlyfalls["FALLS_or_ADL"]
print("Totale NaN in X:", X.isna().sum().sum())
print("Totale NaN in Y:", Y.isna().sum().sum())
print(feature_df_notonlyfalls["FALLS_or_ADL"].value_counts(),"\n")
print(X.value_counts())
print(Y.value_counts())

"""PRIMA DI PASSARE LE FEATURES A RANDOM FOREST E' NECESSARIO TRASFORMARE LE FEATURES CHE CONTENGONO STRINGHE IN FEATURES NUMERICHE
    UTILIZZANDO IL ONE HOT ENCODING"""

groups= feature_df_notonlyfalls["Subj"]
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.3,
    random_state=99
)
#GROUPSHUFFLESPLIT CI FORNISCE SOLO GLI INDICI DELLE RIGHE DEL DATAFRAME DA INSIERIRE NEL DATAFRAME DI TRAIN E DI TEST

train_idx, test_idx = next(
    gss.split(X, Y, groups=groups)
)
#SIAMO POI NOI A DOVER DIRE A PANDAS DI PRENDERE QUELLE RIGHE DEL DATAFRAME X E Y PER IL TEST E TRAIN 

X_train_notonlyfalls = X.iloc[train_idx]
X_test_notonlyfalls = X.iloc[test_idx]

y_train_notonlyfalls = Y.iloc[train_idx]
y_test_notonlyfalls = Y.iloc[test_idx]

#DETERMINAZIONE DELLA COMPOSIZIONE DEI DATAFRAME DI TRAINING E DI TEST, VEDIAMO CHE SOGGETTI FINISCONO NEL DATAFRAME DI TEST E QUALI IN QUELLI DI TRAINING

soggetti_train_notonlyfalls = feature_df_notonlyfalls.iloc[train_idx]["Subj"].unique()
soggetti_test_notonlyfalls = feature_df_notonlyfalls.iloc[test_idx]["Subj"].unique()

#SALVATAGGIO DEI DATAFRAME IN UN FILE CSV

X_train_notonlyfalls.to_csv("X_train_notonlyfalls.csv", index=False)
X_test_notonlyfalls.to_csv("X_test_notonlyfalls.csv", index=False)
y_train_notonlyfalls.to_csv("y_train_notonlyfalls.csv", index=False)
y_test_notonlyfalls.to_csv("y_test_notonlyfalls.csv", index=False)
counting_windows.to_csv("counting_windows.csv", index="False")

#SALVIAMO I SOGGETTI FACENTI PARTE DEL DATAFRAME CON ANCHE SOGGETTI CON SOLO CADUTE E I SOGGETTI FACENTI PARTE 
#DEL DATAFRAME CON SOGGETTI CHE HANNO SOLO CADUTE E ADL IN DEI FILE TXT PER POTER FARE UN CONFRONTO SUI SOGGETTI 
#FACENTI PARTE DEI DATAFRAME NELLE FASI DI TRAIN E DI TEST


with open("Soggetti_train.txt", "w") as file:
    for soggetto in soggetti_train:
        file.write(str(soggetto) + " , ")

with open("Soggetti_test.txt", "w") as file:
    for soggetto in soggetti_test:
        file.write(str(soggetto) + " , ")

with open("Soggetti_train_notonlyfalls.txt", "w") as file:
    for soggetto in soggetti_train_notonlyfalls:
        file.write(str(soggetto) + " , ")

with open("Soggetti_test_notonlyfalls.txt", "w") as file:
    for soggetto in soggetti_test_notonlyfalls:
        file.write(str(soggetto) + " , ")



#ALLENAMENTO DI ISOLATION FOREST. PRENDIAMO SOLO I DATI RELATIVI ALLE ATTVIITA' QUOTIDIANE PER INDIVIDUARE LE ANOMALIE RISPETTO A QUESTI (LE CADUTE)

if_classifier_notonlyfalls = IsolationForest(n_estimators = 100, random_state= 42)
if_classifier_notonlyfalls.fit(X_train_notonlyfalls[y_train_notonlyfalls == "ADL"])

#SI EFFETTUA LA PREDIZIONE SUI DATI DI TEST

y_predif_notonlyfalls = if_classifier_notonlyfalls.predict(X_test_notonlyfalls)
y_predif_notonlyfalls = np.where(y_predif_notonlyfalls == -1, "FALLS", "ADL")
print("Distribuzione y_test:")
print(y_test_notonlyfalls.value_counts())

print("Distribuzione predizioni:")
print(pd.Series(y_predif_notonlyfalls).value_counts())

#SI CONTROLLA L'ACCURATEZZA DEL MODELLO E SI STAMPANO I RISULTATI DEL CAMPIONE DI PREDIZIONE

accuracy_if_notonlyfalls = accuracy_score(y_test_notonlyfalls, y_predif_notonlyfalls)
classification_rep_if_notonlyfalls = classification_report(y_test_notonlyfalls, y_predif_notonlyfalls)
print("Ecco i risultati dell'allenamento di Isolation Forest con i dati relativi ai soggetti che hanno effettuato sia attività quotidiane che cadute\n")
print(f"Accuracy: {accuracy_if_notonlyfalls:.2f}")
print("\nClassification Report:\n", classification_rep_if_notonlyfalls)

#Y= pd.get_dummies(Y, columns=['FALLS_or_ADL'], prefix='FALLS_or_ADL')
#X_train, X_test, y_train, y_test = train_test_split(
    #X, Y, test_size=0.3, random_state = 99, stratify = Y)

#ALLENAMENTO DI UN CLASSIFICATORE RANDOM FOREST

rf_classifier_notonlyfalls = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier_notonlyfalls.fit(X_train_notonlyfalls, y_train_notonlyfalls)

#SI EFFETTUA LA PREDIZIONE SUI DATI DI TEST

y_pred_notonlyfalls = rf_classifier_notonlyfalls.predict(X_test_notonlyfalls)

#SI CONTROLLA L'ACCURATEZZA DEL MODELLO E SI STAMPANO I RISULTATI DEL CAMPIONE DI PREDIZIONE
print("Ecco i risultati dell'allenamento di Random Forest con i dati relativi ai soggetti che hanno effettuato sia attività quotidiane che cadute\n")
accuracy_rf_notonlyfalls = accuracy_score(y_test_notonlyfalls, y_pred_notonlyfalls)
classification_rep_rf_notonlyfalls = classification_report(y_test_notonlyfalls, y_pred_notonlyfalls)

print(f"Accuracy: {accuracy_rf_notonlyfalls:.2f}")
print("\nClassification Report:\n", classification_rep_rf_notonlyfalls)
