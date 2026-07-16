import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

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

smote = SMOTE(sampling_strategy='minority') #crea esempi nella classe rara per riequilibrare il training set
X_train_SMOTE, y_train_SMOTE = smote.fit_resample(X_train,y_train)
# Visualize the proportion of borrowers
show_loan_distrib(y_train_SMOTE)

