import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report


loan_data = pd.read_csv("load_data.csv")
loan_data.head()
# Helper function for data distribution
# Visualize the proportion of borrowers
def show_loan_distrib(data):
  count = ""
  if isinstance(data, pd.DataFrame):
      count = data["not.fully.paid"].value_counts()
  else:
      count = data.value_counts()


  count.plot(kind = 'pie', explode = [0, 0.1], 

              figsize = (6, 6), autopct = '%1.1f%%', shadow = True)
  plt.ylabel("Loan: Fully Paid Vs. Not Fully Paid")
  plt.legend(["Fully Paid", "Not Fully Paid"])
  plt.show()


# Visualize the proportion of borrowers
show_loan_distrib(loan_data)

encoded_loan_data = pd.get_dummies(loan_data, prefix="purpose",   

                                   drop_first=True)#trasforma la variabile categorica purpose in una variabile numerica, in modo tale che gli algoritmi di machine learning la possano capire
print(encoded_loan_data.dtypes)

X = encoded_loan_data.drop('not.fully.paid', axis = 1)#prende tutte le colonne a eccezione di 'not.fully.paid', creando le feature
y = encoded_loan_data['not.fully.paid'] #prende la colonna 'not.fully.paid', creando i target


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30,  #divide in dataset in dati di train e dati di test mettendo il 30% dei dati come dati di test

                                           stratify = y, random_state=2022)

X_train_cp = X_train.copy() #effettua una copia delle features di train
X_train_cp['not.fully.paid'] = y_train #mette in corrispondenza della colonna 'not.fully.paid' dei dati di train i valori target dei dati di train
y_0 = X_train_cp[X_train_cp['not.fully.paid'] == 0] #inserisce i dati qui se la colonna di 'not.fully.paid' contiene il valore 0---> il mutuo è stato interamente pagato
y_1 = X_train_cp[X_train_cp['not.fully.paid'] == 1] #inserisce i dati qui se la colonna di 'not.fully.paid' contiene il valore 1---> il mutuo non è stato finito di pagare
y_0_undersample = y_0.sample(y_1.shape[0]) #porta l'insieme di dati y_0 alla stessa dimensione di y_1 effettuando un'undersampling
loan_data_undersample = pd.concat([y_0_undersample, y_1], axis = 0) #concatena i nuovi dati bilanciati


# Visualize the proportion of borrowers
show_loan_distrib(loan_data_undersample)


X = loan_data_undersample.drop('not.fully.paid', axis = 1) #prende le features del dataset
y = loan_data_undersample['not.fully.paid'] #prende i valori target del dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify = y, random_state=2022) #rieffettua la divisione tra dati di test e dati di train
logistic_classifier = LogisticRegression() #sceglie il classificatore
logistic_classifier.fit(X_train, y_train) #allena il classificatore con i dati di train
y_pred = logistic_classifier.predict(X_test) #testa il classificatore allenato
print(confusion_matrix(y_test,y_pred)) #crea la matrice di confusione
print(classification_report(y_test,y_pred)) #crea il report della classificazione