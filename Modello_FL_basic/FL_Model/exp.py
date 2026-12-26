from typing import List
import pandas as pd
from FL_RandomForest import rfc_exp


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
