import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

#CARICAMENTO DEL DATASET

titanic_data = pd.read_csv('titanic.csv')

#SI ELIMINANO LE RIGHE CHE HANNO DEI VALORI MANCANTI IN SURVIVED

titanic_data = titanic_data.dropna(subset=['Survived'])

#SI SELEZIONANO LE FEATURES COME CLASSE, SESSO, ETA' ECC

X = titanic_data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]
y = titanic_data['Survived']

#SI TRASFORMANO I VALORI DELLA FEATURE SEX IN NUMERI

X['Sex'] = X['Sex'].map({'female': 0, 'male': 1})

#SI RIEMPIONO I VALORI MANCANTI DELL'ETA' CON LA MEDIANA

X['Age'] = X['Age'].fillna(X['Age'].median())

#SI DIVIDONO I DATI IN DATI DI TRAIN E DATI DI TEST

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#SI INIZIALIZZA UN CLASSIFICATORE RANDOM FOREST E SI ALLENA CON I DATI SPLITTATI

rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)

#SI EFFETTUA UNA PREDIZIONE SUI DATI DI TEST

y_pred = rf_classifier.predict(X_test)

#SI CONTROLLA L'ACCURATEZZA DEL MODELLO E SI STAMPANO I RISULTATI DELLA CAMPIONE DI PREDIZIONE

accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", classification_rep)

sample = X_test.iloc[0:1]
prediction = rf_classifier.predict(sample)

sample_dict = sample.iloc[0].to_dict()
print(f"\nSample Passenger: {sample_dict}")
print(f"Predicted Survival: {'Survived' if prediction[0] == 1 else 'Did Not Survive'}")