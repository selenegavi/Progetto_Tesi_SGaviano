import numpy as np
from sklearn.metrics import confusion_matrix,classification_report
import seaborn as sns
import matplotlib.pyplot as plt

#CREIAMO IL NUMPY ARRAY PER LE LABELS PREDETTE E QUELLE REALI

actual    = np.array(
  ['Dog','Dog','Dog','Not Dog','Dog','Not Dog','Dog','Dog','Not Dog','Not Dog'])
predicted = np.array(
  ['Dog','Not Dog','Dog','Not Dog','Dog','Dog','Dog','Dog','Not Dog','Not Dog'])

#CALCOLO DELLA MATRICE DI CONFUSIONE

cm = confusion_matrix(actual,predicted)

#STAMPARE LA MATRICE DI CONFUSIONE CON L'AIUTO DELL'HEATMAP DI SEABORN

sns.heatmap(cm, 
            annot=True,
            fmt='g', #indica come formattare i numeri presenti nelle celle dell'heatmap
            xticklabels=['Dog','Not Dog'],
            yticklabels=['Dog','Not Dog'])
plt.ylabel('Actual', fontsize=13)
plt.title('Confusion Matrix', fontsize=17, pad=20)
plt.gca().xaxis.set_label_position('top') 
plt.xlabel('Prediction', fontsize=13)
plt.gca().xaxis.tick_top()

plt.gca().figure.subplots_adjust(bottom=0.2)
plt.gca().figure.text(0.5, 0.05, 'Prediction', ha='center', fontsize=13)
plt.show()

#REPORT DI CLASSIFICAZIONE BASATO SULLE METRICHE DI CONFUSIONE

print(classification_report(actual, predicted))