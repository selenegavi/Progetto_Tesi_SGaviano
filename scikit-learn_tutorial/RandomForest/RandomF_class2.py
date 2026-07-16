import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

#CARICARE IL DATASET
"""Carichiamo l'iris Dataset che è disponibile con scikit-learn. Contiene informazioni a 
proposito di tre tipi di Iris (i fiori) e le loro rispettive caratteristiche"""

iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target

df

#PREPARAZIONE DEI DATI

X = df.iloc[:, :-1].values#prende tutte le colonne tranne l'ultima
y = df.iloc[:, -1].values #prende solo l'ultima colonna

#DIVISIONE DEI DATI IN DATI DI TRAIN E DI TEST

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#SCALATURA DELLE FEATURE---> Random forest non è altamente sensibile alla scalatura delle feature, ma è buona pratica 
#effettuare la scalatura quando si combinano modelli

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#COSTRUZIONE DEL CLASSIFICATORE RANDOM FOREST
#Lo creiamo, lo alleniamo ed effettuiamo la predizione

classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

#VALUTAZIONE DEL MODELLO

accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')

conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='g', cmap='Blues', cbar=False, 
            xticklabels=iris.target_names, yticklabels=iris.target_names)

plt.title('Confusion Matrix Heatmap')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()

#IMPORTANZA DELLE FEATURES
"""Random Forest fornisce delle intuizioni su quali features sono state le più
importanti per l'effettuazione della predizione"""

feature_importances = classifier.feature_importances_

plt.barh(iris.feature_names, feature_importances)
plt.xlabel('Feature Importance')
plt.title('Feature Importance in Random Forest Classifier')
plt.show()