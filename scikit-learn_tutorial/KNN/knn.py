import numpy as np
from collections import Counter #Counter è utilizzato per contare gli elementi di una lista o iterable
#---> ci aiuta a contare quante volte appare una labels tra i vicini più prossimi

#DEFINIZIONE DELLA DISTANZA EUCLIDEA

def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((np.array(point1) - np.array(point2))**2))

#DEFINIZIONE DELLA FUNZIONE DI PREDIZIONE KNN

def knn_predict(training_data, training_labels, test_point, k):
    distances = []
    for i in range(len(training_data)):
        dist = euclidean_distance(test_point, training_data[i])
        distances.append((dist, training_labels[i])) #salva quanto è distante ogni training point dal test point, insieme alla sua label
    distances.sort(key=lambda x: x[0])#viene utilizzata per ordinare la lista in modo tale che il punto più vicino sia il primo
    k_nearest_labels = [label for _, label in distances[:k]] #sceglie le etichette dei k punti più vicini
    return Counter(k_nearest_labels).most_common(1)[0][0] #Usa counter per capire la label più frequente tra queste k scelte, la più comune diventa la predizione

#DATI DI TRAINING, LABELS E DATI DI TEST

training_data = [[1, 2], [2, 3], [3, 4], [6, 7], [7, 8]]
training_labels = ['A', 'A', 'A', 'B', 'B']
test_point = [4, 5]
k = 3

#PREDIZIONE

prediction = knn_predict(training_data, training_labels, test_point, k)
print(prediction)




