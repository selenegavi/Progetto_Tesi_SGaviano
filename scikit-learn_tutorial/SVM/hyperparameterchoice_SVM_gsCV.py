import pandas as pd 
import numpy as np 
from sklearn.metrics import classification_report, confusion_matrix 
from sklearn.datasets import load_breast_cancer 
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split 
from sklearn.model_selection import GridSearchCV 

#CARICAMENTO E STAMPA DEL DATASET

cancer = load_breast_cancer()

df_feat = pd.DataFrame(cancer['data'], columns=cancer['feature_names'])
df_target = pd.DataFrame(cancer['target'], columns=['Cancer'])

print("Feature Variables: ")
print(df_feat.info())
print("Dataframe looks like : ")
print(df_feat.head())

#SI DIVIDE IL DATASET IN DATI DI TRAINING E DATI DI TEST


X_train, X_test, y_train, y_test = train_test_split( 
						df_feat, np.ravel(df_target),#np.ravel trasforma un array multidimensionale in un array monodimensionale 
				test_size = 0.30, random_state = 101)

#ALLENAMENTO DI UN MODELLO SVM SENZA LA REGOLAZIONE DEGLI IPERPARAMETRI

model = SVC() 
model.fit(X_train, y_train) 

predictions = model.predict(X_test) 
print(classification_report(y_test, predictions))

#POSSIAMO MIGLIORARE LA PERFORMANCE DEL MODELLO REGOLANDO GLI IPERPARAMETRI CON GridSearchCV
#Lo utilizziamo per trovare la giusta combinazione dei parametri C, gamma e kernel per il nostro
#modello SVM

"""
C---> controlla il bilanciamento tra un margine largo (C basso) e il classificare correttamente tutti i data points (C alto)
gamma---> controlla l'influenza sui data points. 
          gamma grande----> porta a un confine stretto e può causare overfitting---> margine di confine stretto tra le classi
kernel---> definisce la funzione usata per trasformare i dati ai fini di separare le classi.
"""


param_grid = {'C': [0.1, 1, 10, 100, 1000], 
			'gamma': [1, 0.1, 0.01, 0.001, 0.0001], 
			'kernel': ['rbf']} #usiamo rbf come kernel perché aiuta a gestire relazioni non lineari tra i dati

grid = GridSearchCV(SVC(), param_grid, refit = True, verbose = 3) 
 
grid.fit(X_train, y_train)

#OTTENERE I MIGLIORI IPERPARAMETRI E IL MIGLIOR MODELLO

print(grid.best_params_) 
 
print(grid.best_estimator_)

#VALUTAZIONE DEL MODELLO OTTIMIZZATO

grid_predictions = grid.predict(X_test) 

print(classification_report(y_test, grid_predictions))