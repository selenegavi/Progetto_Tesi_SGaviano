"""
Modello Federato di Random Forest e Isolation Forest

Si persegue l'idea di far allenare su ogni client i propri Random Forest e Isolation Forest.
Il server effettuerà poi il merge di un sottoinsieme di alberi proveniente da ciascun client 
per ottenere un modello combinat (FedSurF), seguendo l'approccio di aggregazione asincrona sugli alberi 
indipendenti individuati


"""
from typing import List
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime
from utils import evaluate_rfc
from data import load_dataset



def train_rfc(params, X, y, seed):
    """
    Trains an RFC model.
    """
    rfc = RandomForestClassifier(**params, random_state= seed)
    rfc.fit(X, y)
    return rfc


def fed_train_rfc(num_clients, num_trees, client_sizes, client_models, uniform_prob):
    """Conta le finestre di tutti i client e calcola per ognuno la sua quota sul totale"""
    tot_samples = sum(client_sizes)
    """Il client con il 20% dei dati totali riceve probabilità 0,2"""
    prob = [ size / tot_samples for size in client_sizes]
    """Estrae num_trees volte un client casuale, con quelle probabilità. In media il numero delle volte che
    esce un determinato client è proporzionale ai dati, ma c'è della casualità"""
    client_indices = np.random.choice([j for j in range(num_clients)], num_trees, p=prob)
    trees_per_client = np.array([np.sum(client_indices == j) for j in range(num_clients)])

    # error correction if the sampled number of trees exceeds the ones in client's model;
    # basically, if the fed model asks for more trees than the ones in the client's model,
    # the excess trees are sampled at random from other clients with available trees.
    act_trees_per_client = np.array([len(m.estimators_) for m in client_models])#numero di alberi che il client ha davvero
    diff = act_trees_per_client - trees_per_client
    """Fa un controllo per vedere se a un client sono stati assegnati più alberi di quelli che ha davvero
    Nelle due righe sopra calcola infatti il numero degli alberi che il client possiede e fa la differenza (diff) tra il numero di alberi
    che il client possiede e il numero di alberi assegnati. Dopo di che entra nel ciclo while se diff<0. Quindi
    finché (diff<0) toglie un albero dagli alberi assegnati per quel client e ne da uno al client per il quale diff > 0, dunque c'è
    ancora margine. Poi rifà il controllo del diff, finché questo non è più minore di 0, allora esce dal ciclo
    """
    while (diff < 0).any():
        client_neg_idx = np.random.choice(np.where(diff < 0)[0])
        client_pos_idx = np.random.choice(np.where(diff > 0)[0])
        trees_per_client[client_neg_idx] -= 1
        trees_per_client[client_pos_idx] += 1
        diff = act_trees_per_client - trees_per_client

    fed_trees = []
    """Sceglie a caso n alberi dalla sua foresta"""

    for rfc, n in zip(client_models, trees_per_client):
        fed_trees.extend(np.random.choice(rfc.estimators_, n, replace = False)) #E' stato aggiunto replace = False per fare in modo che lo stesso albero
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

    fed_model = RandomForestClassifier()
    fed_model.estimators_ = fed_trees
    fed_model.estimators_ = fed_trees
    """Prende il modello del primo client come riferimento, tanto hanno tutti le stesse classi e le stesse features.
    Va fatto perché il modello federato non si allena con fit, ma effettua un'aggregazione, ma senza queste informazioni predict
    non funziona"""
    ref = client_models[0]
    fed_model.classes_ = ref.classes_
    fed_model.n_classes_ = ref.n_classes_
    fed_model.n_outputs_ = ref.n_outputs_
    fed_model.n_features_in_ = ref.n_features_in_
    fed_model.feature_names_in_ = ref.feature_names_in_
    return fed_model


def find_best_fed_result(num_fed_trees, X_test, y_test, client_sizes, iso_models,
                         uniform_prob):
    best = -1000, None, 0 #Prepara una tupla con 3 valori: - Il punteggio migliore trovato fin'ora; - Il modello corrispondente; - Il suo numero di alberi
    """Parte da un punteggio bassissimo, in modo tale che il punteggio del primo modello provato sarà sicuramente migliore di questo
    e lo rimpiazzerà"""
    nt = num_fed_trees[0] #Scorre la lista dei numeri di alberi da provare
    fed_model = fed_train_rfc(len(client_sizes), nt, client_sizes,iso_models, uniform_prob)
    """fed_c_idx, fed_c_idx_ipcw, fed_ibs = eval_rfc(fed_model, y_train, y_val, X_val)
        if (fed_c_idx_ipcw - 2 * fed_ibs) > best[0]:
            best = fed_c_idx_ipcw - 2 * fed_ibs, fed_model, nt
    _, best_model, nt = best"""
    accuracy, recall, precision, f1 = evaluate_rfc(fed_model, y_test, X_test)
    return nt, accuracy, recall, precision, f1



def rfc_exp(
        seed: int,
        rfc_params: dict,
        num_fed_trees: List[int], #Per questo campo per ora daremo sempre in entrata una lista costituita da un solo
        #elemento, in modo tale che non ci sia una vera e propria scelta, perché per come è fatta la funzione effettua una scelta
        #sui dati di validazione, per ora questo set non esiste, quindi rischia di effettuare la scelta sui dati di test,
        # ma questo potrebbe andare a gonfiare le metriche del modello federato, quindi gli diamo una sola possibilità
        #in maniera tale che non ci sia nessun confronto
) -> pd.DataFrame:
    
    """In riferimento al commento precedente riferito a num_fed_trees, questi accorgimenti sono temporanei e, nel caso in futuro si
    decida di definire un set di validazione, la funzione è già predisposta, nel codice originale, all'ampliamento in questo senso. Quando si individuerà un set
    di validazione, allora si potranno inserire più valori nella lista"""
    
    np.random.seed(seed)

    print(f"[{datetime.now()}] Preparing data...")
    X_test, y_test, subj_test, client_data, num_clients, client_sizes= load_dataset()
    print(type(client_sizes), client_sizes)
    # train/test global model----> QUESTA PARTE E' STATA ELIMINATA PERCHE' NOI ABBIAMO GIA' 
    #TESTATO IL MODELLO CENTRALIZZATO

    # train/test isolated models --> Qui ogni client allena autonomamente la propria foresta
    print(f"[{datetime.now()}] Training isolated models...")
    """Per ogni client, dunque per ogni coppia (X, y) presente in client_data, allena un modello sui suoi dati"""
    iso_models = [train_rfc(rfc_params, X, y, seed) for X, y in client_data] #client_data è generato dalla funzione data_loading
    """Valuta ogni modello sullo stesso test globale, mettendo i risultati in una tabella, una riga per client e una colonna per metrica"""
    iso_metrics = np.array([evaluate_rfc(m, y_test, X_test) for m in iso_models]) #--> da modificare la funzione in modo tale che non chieda più y_train
    """Fa la media della prima colonna per tutti i client e così via, per ottenere la prestazione media di un client
    che lavora da solo"""
    iso_accuracy = np.mean(iso_metrics[:, 0]).item()
    iso_recall = np.mean(iso_metrics[:, 1]).item()#da modificare in base a come compilo eval_rfc
    iso_precision = np.mean(iso_metrics[:, 2]).item()
    iso_f1 = np.mean(iso_metrics[:, 3]).item()

    # train/test federated model
    print(f"[{datetime.now()}] Training federated model...")
    """find_best_fed_result--> Per ogni valore nella lista num_fed_trees costruisce una foresta di alberi
    federata con quel numero totale di alberi, chiama fed_train_rfc e restituisce il numero di alberi scelto (nt) e le 
    metriche sul test
    Se l'ultimo parametro uniform_prob = True --> Gli alberi vengono scelti casualmente
    Se uniform_prob = False --> Si da più probabilità agli alberi che vanno meglio sulla sua validazione
    Questa funzione verrà modificata per eliminare il set di validazione, ma per inserire una validazione
    sarebbe necessario modificare i dati di training togliendone una parte e destinandola alla validazione, 
    ma fare questo non ci permette di allenare il modello federato e il modello centralizzato sugli stessi dati, 
    quindi verrà modificata in questo modo per questo motivo. La utilizzeremo ora solo col booleano True infatti,
    poi quando ci metteremo mano vedremo come modificarla... Il sottoinsieme di alberi verrà dunque scelto casualmente
    """
 
    nt, fed_accuracy, fed_recall, fed_precision, fed_f1 = find_best_fed_result(
        num_fed_trees, X_test, y_test, client_sizes, iso_models, True)


    # return results as pandas dataframe
    print(f"[{datetime.now()}] Logging...")
    res = {
        "seed": [seed],
        "num_clients": [num_clients],
        "model": ["rfc"],
        "model_params": [{"params": rfc_params, "num_fed_trees": nt}],
        "iso_accuracy": [iso_accuracy],
        "iso_recall": [iso_recall],
        "iso_precision": [iso_precision],
        "iso_f1": [iso_f1],
        "fed_accuracy": [fed_accuracy],
        "fed_recall": [fed_recall],
        "fed_precision": [fed_precision],
        "fed_f1": [fed_f1],
    }
    return pd.DataFrame(res)
#Usiamo gli stessi parametri del centralizzato
num_fed_trees= [100]
rfc_params = {"n_estimators" : 100}
seeds = [42,10]
results= []
for seed in seeds:
    res = rfc_exp(seed, rfc_params, num_fed_trees)
    results.append(res)
results = pd.concat(results, ignore_index=True)
metrics = ["fed_accuracy", "fed_recall", "fed_precision", "fed_f1"]
riepilogo = results[metrics].agg(["mean", "std"])
print(results)
print(riepilogo)
res.to_csv("RFC_Results.csv", index = False)
riepilogo.to_csv("RFC_Riepilogo.csv", index = False)





