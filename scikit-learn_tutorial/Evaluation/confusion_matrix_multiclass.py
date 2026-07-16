import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt

y_true = ['Cat'] * 10 + ['Dog'] * 12 + ['Horse'] * 10 #lista delle labels reali
y_pred = ['Cat'] * 8 + ['Dog'] + ['Horse'] + ['Cat'] * 2 + ['Dog'] * 10 + ['Horse'] * 8 + ['Dog'] * 2 #lista delle labels predette dal modello
classes = ['Cat', 'Dog', 'Horse']#lista dei nomi delle classi

#GENERIAMO E VISUALIZZIAMO LA MATRICE DI CONFUSIONE

cm = confusion_matrix(y_true, y_pred, labels=classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes) #crea un oggetto pensato per essere visualizzato per la matrice di confusione
#confusion_matrix=cm ---> passa la matrice di confusione al display
#display_labels=classes --> setta le etichette per matrice di confusione con i nomi delle classi

disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix', fontsize=15, pad=20)
plt.xlabel('Prediction', fontsize=11)
plt.ylabel('Actual', fontsize=11)
plt.gca().xaxis.set_label_position('top')
plt.gca().xaxis.tick_top()
plt.gca().figure.subplots_adjust(bottom=0.2)
plt.gca().figure.text(0.5, 0.05, 'Prediction', ha='center', fontsize=13)

plt.show()

#STAMPA IL REPORT DI CLASSIFICAZIONE

print(classification_report(y_true, y_pred, target_names=classes))