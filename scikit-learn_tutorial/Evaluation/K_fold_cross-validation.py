from sklearn.model_selection import cross_val_score, KFold
from sklearn.svm import SVC
from sklearn.datasets import load_iris

#CARICAMENTO DEL DATASET

iris = load_iris()
X, y = iris.data, iris.target

#CREAZIONE DEL CLASSIFICATORE SVM

svm_classifier = SVC(kernel='linear')#SVC viene utilizzato per costruire il modello Support Vector Machibe
#Stiamo utilizzando un linear kernel, utile per dati separabili linearmente

#DEFINIZIONE DEL NUMERO DELLE PARTIZIONI PER LA CROSS-VALIDATION

num_folds = 5 #Il dataset verrà diviso in 5 parti
kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)

#ESECUZIONE DELLA K-FOLD CROSS VALIDATION

cross_val_results = cross_val_score(svm_classifier, X, y, cv=kf) #divide i dati, allena e valuta il modello automaticamente
#su tutte le partizioni e restituisce l'accuratezza per ogni partizione

#METRICHE DI VALUTAZIONE

print("Cross-Validation Results (Accuracy):")
for i, result in enumerate(cross_val_results, 1):
    print(f"  Fold {i}: {result * 100:.2f}%")
    
print(f'Mean Accuracy: {cross_val_results.mean()* 100:.2f}%')
