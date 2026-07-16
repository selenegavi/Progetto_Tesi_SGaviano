from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
import numpy as np
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=1000, n_features=20, n_informative=10, n_classes=2, random_state=42)

c_space = np.logspace(-5, 8, 15)#Definizione di un range di valori di C usando la scala logaritmica

param_grid = {
    'C': c_space,
    'penalty': ['l1', 'l2']
}

logreg = LogisticRegression(solver='liblinear')

logreg_cv = GridSearchCV(logreg, param_grid, cv=5)#Prova tutte le combinazioni presenti in param_grid e usa la 
#cross validation con 5 folds

logreg_cv.fit(X, y)

print("Tuned Logistic Regression Parameters: {}".format(logreg_cv.best_params_))#Restituisce l'iperparametro migliore e il corrispondente validation score
print("Best score is {}".format(logreg_cv.best_score_))