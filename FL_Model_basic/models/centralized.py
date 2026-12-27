from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest
from data import load_dataset
from utils import evaluate_if, evaluate_rfc

#Nel caso si decidesse di utilizzare più parametri è bene inserire due dizionari in ingresso, differenziati
#per tipo di modello (RandomForest, IsolationForest)
def centralized_train(
        seed: int,
        centralized_params: dict,
        
) :
    #ALLENAMENTO DI ISOLATION FOREST. PRENDIAMO SOLO I DATI RELATIVI ALLE ATTVIITA' QUOTIDIANE PER INDIVIDUARE LE ANOMALIE RISPETTO A QUESTI (LE CADUTE)
    np.random.seed(seed)

    print(f"[{datetime.now()}] Preparing data...")
    X_test, y_test, subj_test, client_data, num_clients, client_sizes, X_train, y_train= load_dataset()

    if_model = IsolationForest(**centralized_params, random_state= seed)
    if_model.fit(X_train[y_train == "ADL"])

    #SI EFFETTUA LA PREDIZIONE SUI DATI DI TEST

    #y_predif_notonlyfalls = if_classifier_notonlyfalls.predict(X_test)
    #y_predif_notonlyfalls = np.where(y_predif_notonlyfalls == -1, "FALLS", "ADL")
    print("Distribuzione y_test:")
    print(y_test.value_counts())
    #print("Distribuzione predizioni:")
    #print(pd.Series(y_predif_notonlyfalls).value_counts())

    #SI CONTROLLA L'ACCURATEZZA DEL MODELLO E SI STAMPANO I RISULTATI DEL CAMPIONE DI PREDIZIONE

    #accuracy_if_notonlyfalls = accuracy_score(y_test, y_predif_notonlyfalls)
    #classification_rep_if_notonlyfalls = classification_report(y_test, y_ifpred)
    print("Ecco i risultati dell'allenamento di Isolation Forest con i dati relativi ai soggetti che hanno effettuato sia attività quotidiane che cadute\n")
    #print(f"Accuracy: {accuracy_if_notonlyfalls:.2f}")
    #print("\nClassification Report:\n", classification_rep_if_notonlyfalls)
    central_if_accuracy, central_if_recall, central_if_precision, central_if_f1= evaluate_if(if_model, y_test, X_test)
    print("Accuracy: ", central_if_accuracy, "Recall: ", central_if_recall, "Precision: ", central_if_precision, "F1: ", central_if_f1)
    
    #ALLENAMENTO DI UN CLASSIFICATORE RANDOM FOREST

    rf_model = RandomForestClassifier(**centralized_params, random_state=seed)
    rf_model.fit(X_train, y_train)

    #SI EFFETTUA LA PREDIZIONE SUI DATI DI TEST

    #y_pred_notonlyfalls = rf_classifier_notonlyfalls.predict(X_test)

    #SI CONTROLLA L'ACCURATEZZA DEL MODELLO E SI STAMPANO I RISULTATI DEL CAMPIONE DI PREDIZIONE
    print("Ecco i risultati dell'allenamento di Random Forest con i dati relativi ai soggetti che hanno effettuato sia attività quotidiane che cadute\n")
    #accuracy_rf_notonlyfalls = accuracy_score(y_test, y_pred_notonlyfalls)
    #classification_rep_rf_notonlyfalls = classification_report(y_test, y_rfpred)
    central_rf_accuracy, central_rf_recall, central_rf_precision, central_rf_f1= evaluate_rfc(rf_model, y_test, X_test)

    #print(f"Accuracy: {accuracy_rf_notonlyfalls:.2f}")
    #print("\nClassification Report:\n", classification_rep_rf_notonlyfalls)
    print("Accuracy: ", central_rf_accuracy, "Recall: ", central_rf_recall, "Precision: ", central_rf_precision, "F1: ", central_rf_f1)
    
    res = {
        "seed": [seed],
        "model_params": [centralized_params],
        "central_if_accuracy": [central_if_accuracy],
        "central_if_recall": [central_if_recall],
        "central_if_precision": [central_if_precision],
        "central_if_f1": [central_if_f1],
        "central_rf_accuracy": [central_rf_accuracy],
        "central_rf_recall": [central_rf_recall],
        "central_rf_precision": [central_rf_precision],
        "central_rf_f1": [central_rf_f1],
        }
    return pd.DataFrame(res)