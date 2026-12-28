from typing import List
import pandas as pd
from FL_RandomForest import rfc_exp
from FL_IsolationForest import if_exp
from centralized import centralized_train
from utils import tabella_modelli


#Usiamo gli stessi parametri del centralizzato
num_fed_trees= [100]
params = {"n_estimators" : 100}
seeds = [42,10, 80, 52, 60, 70, 35, 25, 95, 85]
results_federatedRF, results_federatedIF, results_centralized= [], [], []

for seed in seeds:
    res_if = if_exp(seed, params, num_fed_trees)
    results_federatedIF.append(res_if)
results_federatedIF = pd.concat(results_federatedIF, ignore_index=True)

for seed in seeds:
    res_rf = rfc_exp(seed, params, num_fed_trees)
    results_federatedRF.append(res_rf)
results_federatedRF = pd.concat(results_federatedRF, ignore_index=True)
metrics_fed = ["fed_accuracy", "fed_recall", "fed_precision", "fed_f1"]
#riepilogo = results_federatedRF[metrics_fed].agg(["mean", "std"])

for seed in seeds:
    res_cen = centralized_train(seed, params)
    results_centralized.append(res_cen)
results_centralized = pd.concat(results_centralized, ignore_index=True)
metrics_centr_if = ["central_if_accuracy", "central_if_recall", "central_if_precision", "central_if_f1"]
metrics_centr_rf = ["central_rf_accuracy", "central_rf_recall", "central_rf_precision", "central_rf_f1"]

tabella = pd.concat([
    tabella_modelli(results_federatedIF, "fed_IF", "IF federato"),
    tabella_modelli(results_federatedIF, "iso_IF", "IF isolati (media client)"),
    tabella_modelli(results_federatedRF, "fed_RF", "RF federato"),
    tabella_modelli(results_federatedRF, "iso_RF", "RF isolati (media client)"),
    tabella_modelli(results_centralized, "central_rf", "RF centralizzato"),
    tabella_modelli(results_centralized, "central_if", "IF centralizzato")
])

tabella.index.name = "modello"

print(tabella)
tabella.to_csv("Tabella_confronto.csv")

"""riepilogo_if = results_centralized[metrics_centr_if].agg(["mean", "std"])
riepilogo_rf = results_centralized[metrics_centr_rf].agg(["mean", "std"])



print(results_centralized)
print(riepilogo_if)
print(riepilogo_rf)
print(riepilogo)
results_federatedRF.to_csv("RFC_Results.csv", index = False)
riepilogo.to_csv("RFF_Riepilogo.csv")
results_centralized.to_csv("Centralized_Results.csv")
riepilogo_if.to_csv("IFC_Riepilogo.csv")
riepilogo_rf.to_csv("RFC_Riepilogo.csv")"""
