from sklearn.model_selection import train_test_split
from sklearn import datasets, linear_model, metrics
#THE SOFTMAX FUNCTION IS USED IN PLACE OF THE SIGMOID FUNCTION

#CREAZIONE DEL DATASET E DIVISIONE IN DATI DI TRAIN E DATI DI TEST

digits = datasets.load_digits()

X = digits.data
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=1)

#INIZIALIZZAZIONE DEL CLASSIFICATORE E ALLENAMENTO

reg = linear_model.LogisticRegression(max_iter=10000, random_state=0)
reg.fit(X_train, y_train)

#PREDIZIONE

y_pred = reg.predict(X_test)

#VALUTAZIONE ATTRAVERSO LA METRICA DELL'ACCURATEZZA

print(f"Logistic Regression model accuracy: {metrics.accuracy_score(y_test, y_pred) * 100:.2f}%")