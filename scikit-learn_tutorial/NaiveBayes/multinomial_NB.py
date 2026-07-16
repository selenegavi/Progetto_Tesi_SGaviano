import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

#CREAZIONE DEL DATASET

data = {
    'text': [
        'Free money now',
        'Call now to claim your prize',
        'Meet me at the park',
        'Let’s catch up later',
        'Win a new car today!',
        'Lunch plans?',
        'Congratulations! You won a lottery',
        'Can you send me the report?',
        'Exclusive offer for you',
        'Are you coming to the meeting?'
    ],
    'label': ['spam', 'spam', 'not spam', 'not spam', 'spam', 'not spam', 'spam', 'not spam', 'spam', 'not spam']
}

df = pd.DataFrame(data)

#MAPPATURA DELLE LABELS IN VALORI NUMERICI

df['label'] = df['label'].map({'spam': 1, 'not spam': 0})

#DIVISIONE DEI DATI IN DATI DI TRAINING E DI TEST

X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#VETTORIZZAZIONE DEI DATI

vectorizer = CountVectorizer()#Viene utilizzato per convertire i dati in forma numerica, con questo metodo trasformiamo il testo
#in vettori contando l'occorrenza di ogni parola

X_train_vectors = vectorizer.fit_transform(X_train)#Impara il vocabolario dai dati di training e lo converte in una matrice di feature
X_test_vectors = vectorizer.transform(X_test)#converte i dati di test nello stesso spazio di feature usando il vocabolario appreso

#ALLENARE IL MODELLO NAIVE BAYES

model = MultinomialNB()
model.fit(X_train_vectors, y_train)

#EFFETTUARE PREDIZIONI E VALUTAZIONE DELL'ACCURATEZZA

y_pred = model.predict(X_test_vectors)#---> genera le labels previste per i dati di test del dataset
accuracy = accuracy_score(y_test, y_pred)#---> confronta le labels previste con quelle effettive per misurare l'accuratezza del modello
print(f"Accuracy: {accuracy * 100:.2f}%\n")

#PREVEDENDO PER UN MESSAGGIO DI UN CLIENTE

custom_message = ["Congratulations, you've won a free vacation"]
print(custom_message)
custom_vector = vectorizer.transform(custom_message)
prediction = model.predict(custom_vector)
print("Prediction for custom message:", "Spam" if prediction[0] == 1 else "Not Spam")
