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

"""Sceglie gli alberi della foresta federata, decidendo quanti alberi prendere da ogni client in proporzione 
al numero di finestre presenti nella sua partizione di dataset, e quali, in modo casuale ed evitando le ripetizioni.
Restituisce una lista per un array per client, contenente le posizioni sugli alberi scelti"""

def select_trees(num_clients, num_trees, client_sizes, client_models):
    #Conta le finestre di tutti i client e calcola per ognuno la sua quota sul totale"""
    tot_samples = sum(client_sizes)
    #Il client con il 20% dei dati totali riceve probabilità 0,2"""
    prob = [ size / tot_samples for size in client_sizes]
    #Estrae num_trees volte un client casuale, con quelle probabilità. In media il numero delle volte che
    #esce un determinato client è proporzionale ai dati, ma c'è della casualità
    client_indices = np.random.choice([j for j in range(num_clients)], num_trees, p=prob)
    trees_per_client = np.array([np.sum(client_indices == j) for j in range(num_clients)])

    # error correction if the sampled number of trees exceeds the ones in client's model;
    # basically, if the fed model asks for more trees than the ones in the client's model,
    # the excess trees are sampled at random from other clients with available trees.
    act_trees_per_client = np.array([len(m.estimators_) for m in client_models])#numero di alberi che il client ha davvero
    diff = act_trees_per_client - trees_per_client
    #Fa un controllo per vedere se a un client sono stati assegnati più alberi di quelli che ha davvero
    #Nelle due righe sopra calcola infatti il numero degli alberi che il client possiede e fa la differenza (diff) tra il numero di alberi
    #che il client possiede e il numero di alberi assegnati. Dopo di che entra nel ciclo while se almeno un valore di diff è negativo. Quindi
    #finché (diff<0) toglie un albero dagli alberi assegnati per quel client e ne da uno al client per il quale diff > 0, dunque c'è
    #ancora margine. Poi rifà il controllo del diff, finché questo non è più minore di 0, allora esce dal ciclo
    
    while (diff < 0).any():
        client_neg_idx = np.random.choice(np.where(diff < 0)[0])
        client_pos_idx = np.random.choice(np.where(diff > 0)[0])
        trees_per_client[client_neg_idx] -= 1
        trees_per_client[client_pos_idx] += 1
        diff = act_trees_per_client - trees_per_client

    selected = []
    #Sceglie a caso n alberi dalla sua foresta
    #Otteniamo così una lista di array, con un elemento per client, nello stesso ordine di client_models
    #Ogni array contiene le posizioni degli alberi scelti da quel client e la lunghezza degli array è il numero di alberi presi da quel client
    for model,n in zip(client_models, trees_per_client):
        selected.append(np.random.choice(len(model.estimators_), n, replace = False)) #E' stato aggiunto replace = False per fare in modo che lo stesso albero
        #Non venga scelto più di una volta
        """else:
        tree_scores = []
        for rsf, (_, yc_t), (Xc_v, yc_v) in zip(client_models, client_data, val_client_data):
            train_times = np.sort(np.unique(yc_t["time"]))
            val_times = np.sort(np.unique(yc_v["time"]))[:-1]
            max_time = np.min([train_times[-1], val_times[-1]])
            times = np.linspace(np.min(yc_v["time"]), max_time, num=100)
            tree_survs = [t.predict_survival_function(Xc_v) for t in rsf.estimators_]
            tree_preds = [np.asarray([fn(times) for fn in survs]) for survs in tree_survs]
            tree_ibs = [integrated_brier_score(yc_t, yc_v, preds, times) for preds in tree_preds]
            tree_ibs = np.array(tree_ibs)
            sim = 1 / tree_ibs
            sim = (sim - np.min(sim)) / (np.max(sim) - np.min(sim))
            sim /= np.sum(sim)
            tree_scores.append(sim)"""

        """for rfc, n, prob in zip(client_models, trees_per_client, tree_scores):
            fed_trees.extend(np.random.choice(rfc.estimators_, n, p=prob))"""

    return selected