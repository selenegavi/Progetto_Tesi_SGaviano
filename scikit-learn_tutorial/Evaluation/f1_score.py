from sklearn.metrics import f1_score

#CALCOLO F1 SCORE MULTICLASSE

y_true = [0, 1, 2, 2, 2, 2, 1, 0, 2, 1, 0]
y_pred = [0, 0, 2, 2, 1, 2, 1, 0, 1, 2, 1]

f1_per_class = f1_score(y_true, y_pred, average=None)
f1_micro = f1_score(y_true, y_pred, average='micro')#Calcola le metriche globali contando il totale dei TP, FN e FP
f1_macro = f1_score(y_true, y_pred, average='macro')#Fa la media dell'F1 score di ogni classe senza considerare lo squilibrio tra le classi 
f1_weighted = f1_score(y_true, y_pred, average='weighted')#Considera lo squilibrio tra le classi pesando l'F1 score in base al numero di casi reali per ciascuna classe

print("F1 score per class:", f1_per_class)
print("Micro-average F1 score:", f1_micro)
print("Macro-average F1 score:", f1_macro)
print("Weighted-average F1 score:", f1_weighted)