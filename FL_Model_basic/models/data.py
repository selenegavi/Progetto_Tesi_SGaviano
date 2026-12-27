""
"Importeremo i dati dai csv creati dal modello centralizzato, in modo tale da utilizzare le stesse finestre di train e di test"
"presenti lì"
""

import pandas as pd
import os


def load_dataset():
  #I dataframe dei target diventano delle Series, in modo tale da poterle trattare esattamente come nel modello centralizzato
  X_train = pd.read_csv('../data/X_train_notonlyfalls.csv')
  y_train = pd.read_csv('../data/y_train_notonlyfalls.csv')["FALLS_or_ADL"]
  X_test = pd.read_csv('../data/X_test_notonlyfalls.csv')
  y_test = pd.read_csv('../data/y_test_notonlyfalls.csv')["FALLS_or_ADL"]

  subj_train = X_train['ID_File'].str.split('_').str[0]

  #subj_test lo teniamo nel caso decidessimo di fare l'analisi dei falsi allarmi anche nel
  #caso del modello federato

  subj_test = X_test['ID_File'].str.split('_').str[0]

  X_train = X_train.drop(columns = ['ID_File'])
  X_test = X_test.drop(columns = ['ID_File'])

  #Generazione della lista client_data, la quale riporta, per ogni numero del client, una porzione di dati relativi al client corrispondente
  #I dati di test non devono essere partizionati, ma devono rimanere nel server centrale.

  """X_train.groupby divide le righe di X_train in base al soggetto, anche se subj_train non è una colonna di X_train, ma sappiamo
#che hanno gli stessi indici, in quanto si tratta di una Series che abbiamo ricavato da X_train 
# A ogni giro del ciclo otteniamo subj e le relative righe di dati a lui riferite
#y_train.loc[X_client.index] prende da y_train le etichette delle stesse righe, così X e y di ogni client restino allineati """

  client_data, client_subjects, client_sizes = [], [], []
  for subj, X_client in X_train.groupby(subj_train): 
        client_subjects.append(subj)
        client_sizes.append(len(X_client))
        client_data.append((X_client, y_train.loc[X_client.index]))

  for subj, (X_client, y_client) in zip(client_subjects, client_data):
      print(subj, len(X_client))

  num_clients = len(client_subjects)
  print("\n",num_clients)

  return X_test, y_test, subj_test, client_data, num_clients, client_sizes, X_train, y_train

    