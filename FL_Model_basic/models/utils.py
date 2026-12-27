from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import pandas as pd

def evaluate_predictions(y_test, y_pred):
    #y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, pos_label="FALLS")
    precision = precision_score(y_test, y_pred, pos_label="FALLS")
    f1 = f1_score(y_test, y_pred, pos_label="FALLS")

    return accuracy, recall, precision, f1

def evaluate_rfc(model, y_test, X_test):
    return evaluate_predictions(y_test, model.predict(X_test))

def evaluate_if(model, y_test, X_test):
    y_pred = model.predict(X_test)
    y_pred = np.where(y_pred == -1, "FALLS", "ADL")
    return evaluate_predictions(y_test, y_pred)

def tabella_modelli(df, prefisso, name):
    metrics = ["accuracy", "recall", "precision", "f1"]
    columns = [f"{prefisso}_{m}" for m in metrics]
    mean = df[columns].mean().to_numpy()
    dev = df[columns].std().to_numpy()
    riga = {m: f"{mu:.3f} +- {sd:.3f}" for m,mu,sd in zip (metrics, mean, dev)}
    return pd.DataFrame(riga, index=[name])