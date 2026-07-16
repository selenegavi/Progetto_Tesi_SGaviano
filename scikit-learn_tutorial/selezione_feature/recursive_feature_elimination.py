from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = load_breast_cancer()#importa il dataset e lo inizializza
X, y = data.data, data.target #divide le features dal target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) #Divide il dataset in parte di train (70%) e parte di test (30%) e fissa il random_state

# Define the base model
model = LogisticRegression(max_iter=5000) 

# Apply RFE
rfe = RFE(estimator=model, n_features_to_select=10) #fissa il numero di features a cui l'algoritmo si deve fermare
rfe.fit(X_train, y_train)#allena RFE sui dati di train

# Predict and evaluate
y_pred = rfe.predict(X_test) #il modello viene testato sui dati di test
print("Selected features:", rfe.support_)
print("Test Accuracy:", accuracy_score(y_test, y_pred)) #viene calcolata l'accuratezza del modello dopo la selezione delle features