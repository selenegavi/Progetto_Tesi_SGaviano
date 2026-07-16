import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

#GENERIAMO E DIVIDIAMO I DATI

X, y = make_classification(
    n_samples=1000, n_features=20, n_classes=2, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

#ALLENIAMO I DIFFERENTI MODELLI
#Creiamo un oggetto che contiene il classificatore LogisticRegression e lo alleniamo
#Creiamo poi un oggetto che contiene un secondo classificatore RandomForestClassifier che alleniamo con gli stessi
#dati di training utilizzati per il LogisticRegression

logistic_model = LogisticRegression(random_state=42)#fissiamo il random state per ottenere gli stessi risultati ogni volta che 
#eseguiamo il codice
logistic_model.fit(X_train, y_train)

random_forest_model = RandomForestClassifier(n_estimators=100, random_state=42)#creiamo un random forest con 100 alberi
random_forest_model.fit(X_train, y_train)#lo alleniamo

#PREDIZIONI
#Utilizzando i dati di test e un modello Logistic Regression allenato il codice predice
#la probabilità delle classi positive
#Stessa cosa viene fatta per il modello Random Forest per produrre le probabilità proiettate per le classi positive
y_pred_logistic = logistic_model.predict_proba(X_test)[:, 1]
y_pred_rf = random_forest_model.predict_proba(X_test)[:, 1]

#CREAZIONE DI UN DATAFRAME
#Utilizzando i dati di test il codice crea un DataFrame chiamato test_df con colonne etichettate come "True", "Logistic" e "RandomForest"
#e aggiunge le etichette true e le probabilità previste dai modelli Random Forest e Logistic Regression
test_df = pd.DataFrame(
    {'True': y_test, 'Logistic': y_pred_logistic, 'RandomForest': y_pred_rf})

#STAMPA DELLA CURVA ROC

plt.figure(figsize=(7, 5))

for model in ['Logistic', 'RandomForest']:
    fpr, tpr, _ = roc_curve(test_df['True'], test_df[model])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{model} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'r--', label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for Two Models')
plt.legend()
plt.show()


