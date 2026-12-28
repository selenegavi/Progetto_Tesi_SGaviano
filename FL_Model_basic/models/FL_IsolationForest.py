"""
Modello Federato di Random Forest e Isolation Forest

Si persegue l'idea di far allenare su ogni client i propri Random Forest e Isolation Forest.
Il server effettuerà poi il merge di un sottoinsieme di alberi proveniente da ciascun client 
per ottenere un modello combinato, seguendo l'approccio di aggregazione asincrona sugli alberi 
indipendenti individuati


"""
from typing import List
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from datetime import datetime
from utils import evaluate_if, select_trees
from data import load_dataset



def train_if(params, X, y, seed):
    """
    Trains an IF model.
    """
    iff_model = IsolationForest(**params, random_state= seed)
    iff_model.fit(X[y== "ADL"])
    return iff_model


def fed_train_if(num_clients, num_trees, client_sizes, client_models):
    #select_trees decide quali alberi prendere da ogni client e ne restituisce le posizioni
    selected = select_trees(num_clients, num_trees, client_sizes, client_models)
    #Per ogni singolo client prende la lista di client e relativi modelli e la lista delle posizioni
    #ed estrae da ogni client gli alberi e le informazioni che li accompagnano, andando quindi anche a creare la lista
    #degli alberi e di tutte le relative informazioni (features, lunghezza dei percorsi, correzione c(n) delle foglie)
    trees, features, path_lengths, avg_path_lengths = [], [], [], []
    for model, positions in zip (client_models, selected):
        for i in positions:
            trees.append(model.estimators_[i])
            features.append(model.estimators_features_[i])
            path_lengths.append(model._decision_path_lengths[i])
            avg_path_lengths.append(model._average_path_length_per_tree[i])
    #Inizializziamo il modello federato
    fed_model = IsolationForest()
    #Carichiamo le liste di alberi e parametri estratti precedentemente da ciascun client sul modello federato
    fed_model.estimators_ = trees
    fed_model.estimators_features_= features
    fed_model._decision_path_lengths = path_lengths
    fed_model._average_path_length_per_tree = avg_path_lengths
    #Copiamo dal primo client gli attributi uguali per tutti
    ref = client_models[0]
    fed_model._max_samples = ref._max_samples
    fed_model.max_samples_ = ref.max_samples_
    fed_model._max_features = ref._max_features
    fed_model.offset_ = ref.offset_
    fed_model.n_features_in_ = ref.n_features_in_
    fed_model.feature_names_in_ = ref.feature_names_in_

    return fed_model


def find_best_fed_result(num_fed_trees, X_test, y_test, client_sizes, iso_models):
    #best = -1000, None, 0 #Prepara una tupla con 3 valori: - Il punteggio migliore trovato fin'ora; - Il modello corrispondente; - Il suo numero di alberi
    """Parte da un punteggio bassissimo, in modo tale che il punteggio del primo modello provato sarà sicuramente migliore di questo
    e lo rimpiazzerà"""
    nt = num_fed_trees[0] #Scorre la lista dei numeri di alberi da provare anche se nel nostro esperimento abbiamo un solo valore
    fed_model = fed_train_if(len(client_sizes), nt, client_sizes,iso_models)
    """fed_c_idx, fed_c_idx_ipcw, fed_ibs = eval_rfc(fed_model, y_train, y_val, X_val)
        if (fed_c_idx_ipcw - 2 * fed_ibs) > best[0]:
            best = fed_c_idx_ipcw - 2 * fed_ibs, fed_model, nt
    _, best_model, nt = best"""
    accuracy, recall, precision, f1 = evaluate_if(fed_model, y_test, X_test)
    return nt, accuracy, recall, precision, f1



def if_exp(
        seed: int,
        if_params: dict,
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
    X_test, y_test, subj_test, client_data, num_clients, client_sizes, X_train, y_train= load_dataset()
    #print(type(client_sizes), client_sizes)
    client_adl_sizes = [len(X) for X, _ in client_data]
    # train/test global model----> QUESTA PARTE E' STATA ELIMINATA PERCHE' NOI ABBIAMO GIA' 
    #TESTATO IL MODELLO CENTRALIZZATO IN SEPARATA SEDE

    # train/test isolated models --> Qui ogni client allena autonomamente la propria foresta
    print(f"[{datetime.now()}] Training isolated models...")
    """Per ogni client, dunque per ogni coppia (X, y) presente in client_data, allena un modello sui suoi dati"""
    iso_models = [train_if(if_params, X, y, seed) for X, y in client_data] #client_data è generato dalla funzione data_loading
    """Valuta ogni modello sullo stesso test globale, mettendo i risultati in una tabella, una riga per client e una colonna per metrica"""
    iso_metrics = np.array([evaluate_if(m, y_test, X_test) for m in iso_models])
    """Fa la media della prima colonna per tutti i client e così via, per ottenere la prestazione media di un client
    che lavora da solo"""
    iso_accuracy = np.mean(iso_metrics[:, 0]).item()
    iso_recall = np.mean(iso_metrics[:, 1]).item()
    iso_precision = np.mean(iso_metrics[:, 2]).item()
    iso_f1 = np.mean(iso_metrics[:, 3]).item()

    # train/test federated model
    print(f"[{datetime.now()}] Training federated model...")
    """find_best_fed_result--> Per ogni valore nella lista num_fed_trees costruisce una foresta di alberi
    federata con quel numero totale di alberi, chiama fed_train_if e restituisce il numero di alberi scelto (nt) e le 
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
        num_fed_trees, X_test, y_test, client_adl_sizes, iso_models)


    # return results as pandas dataframe
    print(f"[{datetime.now()}] Logging...")
    res = {
        "seed": [seed],
        "num_clients": [num_clients],
        "model": ["if"],
        "model_params": [{"params": if_params, "num_fed_trees": nt}],
        "iso_IF_accuracy": [iso_accuracy],
        "iso_IF_recall": [iso_recall],
        "iso_IF_precision": [iso_precision],
        "iso_IF_f1": [iso_f1],
        "fed_IF_accuracy": [fed_accuracy],
        "fed_IF_recall": [fed_recall],
        "fed_IF_precision": [fed_precision],
        "fed_IF_f1": [fed_f1],
    }
    return pd.DataFrame(res)





