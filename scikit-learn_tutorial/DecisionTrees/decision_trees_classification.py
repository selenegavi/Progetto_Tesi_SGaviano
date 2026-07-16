"""
SINTASSI DECISIONTREECLASSIFIER:

class sklearn.tree.DecisionTreeClassifier(
    *,
    criterion='gini', --> criterio utilizzato per valutare la qualità dello split
    splitter='best', --> può essere best o random, si tratta della strategia per scegliere lo split
    max_depth=None, ---> massima profondità dell'albero
    min_samples_split=2, --> numero minimo di campioni necessari per splittare un nodo
    min_samples_leaf=1, --> numero minimo di campioni necessari in un nodo foglia
    min_weight_fraction_leaf=0.0,
    max_features=None, --> numero di features considerate per ogni split
    random_state=None,
    max_leaf_nodes=None,---> numero massimo di nodi foglia
    min_impurity_decrease=0.0,---> minimo della riduzione di impurità necessario per splittare un nodo
    class_weight=None,---> bilancia la distribuzione delle classi assegnando un peso
    ccp_alpha=0.0,---> controlla la forza della potatura per ridurre l'overfitting
    monotonic_cst=None
)
"""

#IMPLEMENTAZIONE VERA E PROPRIA

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV

#CARICAMENTO DEL DATASET

data = load_iris()
X = data.data  
y = data.target

#DIVISIONE DEL DATASET IN DATI DI TRAIN E DATI DI TEST

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state = 99)

#DEFINIZIONE DEL MODELLO

clf = DecisionTreeClassifier(random_state=1)

#ALLENAMENTO DEL MODELLO

clf.fit(X_train, y_train)

#EFFETTUAZIONE DELLA PREDIZIONE E CALCOLO DELLA METRICA DELL'ACCURATEZZA

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy}')

#REGOLAZIONE DEGLI IPERPARAMETRI


param_grid = {
    'max_depth': range(1, 10, 1),
    'min_samples_leaf': range(1, 20, 2),
    'min_samples_split': range(2, 20, 2),
    'criterion': ["entropy", "gini"]
}

tree = DecisionTreeClassifier(random_state=1)

grid_search = GridSearchCV(estimator=tree, param_grid=param_grid, 
                           cv=5, verbose=True)
grid_search.fit(X_train, y_train)

print("best accuracy", grid_search.best_score_)
print(grid_search.best_estimator_)

#VISUALIZZAZIONE DEL CLASSIFICATORE DECISION TREE


 
tree_clf = grid_search.best_estimator_

plt.figure(figsize=(18, 15))
plot_tree(tree_clf, filled=True, feature_names=data.feature_names,
          class_names=data.target_names)
plt.show()


