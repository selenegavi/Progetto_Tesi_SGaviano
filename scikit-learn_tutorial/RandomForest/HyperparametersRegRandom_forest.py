from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

#CARICHIAMO IL DATASET, CREIAMO IL NOSTRO CLASSIFICATORE IMPOSTANDO MANUALMENTE GLI IPERPARAMETRI
#LO ALLENIAMO ED EFFETTUIAMO LA PREDIZIONE
data = pd.read_csv("heart.csv")
data.head(7)

X = data.drop("target", axis=1)
y = data['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestClassifier(
    n_estimators=100, 
    max_features="sqrt", 
    max_depth=6, 
    max_leaf_nodes=6
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_pred, y_test))

#REGOLAZIONE DEGLI IPERPARAMETRI UTILIZZANDO GRIDSEARCHCV

#Contiene gli iperparametri e i loro possibili valori, GridSearchCV prova ogni combinazione tra questi valori per trovare
#il set di parametri che performi meglio

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'bootstrap': [True, False]
}

#

grid_search = GridSearchCV(RandomForestClassifier(), param_grid=param_grid, cv=5)#Passiamo RandomForestClassifier()  come istanza al modello e alleniamo GridSearchCV trovando i
#dati di training per trovare i parametri migliori
grid_search.fit(X_train, y_train)#Stampa il modello RandomForest che ha la migliore combinazione di iperparametri ottenuti dalla ricerca

print("Best Parameters:", grid_search.best_params_)
print("Best Estimator:", grid_search.best_estimator_)

#AGGIORNAMENTO DEL MODELLO

model_grid = RandomForestClassifier(max_depth=3,
                                    max_features="log2",
                                    max_leaf_nodes=3,
                                    n_estimators=50)
model_grid.fit(X_train, y_train)
y_pred_grid = model_grid.predict(X_test)
print(classification_report(y_pred_grid, y_test))

#REGOLAZIONE DEI PARAMETRI CON RANDOMIZEDSEARCHCV

random_search = RandomizedSearchCV(RandomForestClassifier(),
                                   param_grid)
random_search.fit(X_train, y_train)
print(random_search.best_estimator_)

#AGGIORNAMENTO DEL MODELLO

model_random = RandomForestClassifier(max_depth=3,
                                      max_features='log2',
                                      max_leaf_nodes=6,
                                      n_estimators=100)
model_random.fit(X_train, y_train)
y_pred_rand = model_random.predict(X_test)
print(classification_report(y_pred_rand, y_test))
