from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.svm import SVC

"""EFFETTUIAMO UNA PREDIZIONE DEI CASI IN CUI UN CANCRO E' BENIGNO O MALIGNO
USANDO DATI STORICI DEI PAZIENTI A CUI E' STATO DIAGNOSTICATO IL CANCRO. 
QUESTI DATI RIPORTANO ATTRIBUTI INDIPENDENTI COME: LA DIMENSIONE DEL TUMORE, TEXTURE, E ALTRI.
UTILIZZIAMO UN CLASSIFICATORE SVM PER DIFFERENZIARE I CASI DI TUMORE MALIGNO DA QUELLI DI TUMORE BENIGNO
"""

#CARICAMENTO DEL DATASET

cancer = load_breast_cancer()
X = cancer.data[:, :2]
y = cancer.target

#INIZIALIZZAZIONE DEL CLASSIFICATORE

svm = SVC(kernel="linear", C=1)#crea un classificatore di vettori di supporto con un kernel lineare e un parametro di regolarizzazione C=1
svm.fit(X, y)#allena il modello SVM sulle features della matrice X e le etichette target y

#VISUALIZZA IL CONFINE DECISIONALE DEL MODELLO ALLENATO CON UNA MAPPA DI COLORI SPECIFICA

DecisionBoundaryDisplay.from_estimator(
        svm,
        X,
        response_method="predict",
        alpha=0.8,
        cmap="Pastel1",
        xlabel=cancer.feature_names[0],
        ylabel=cancer.feature_names[1],
    )

#CREA UNO SCATTER PLOT DEI DATA POINTS, COLORATA IN BASE ALLE LORO LABELS

plt.scatter(X[:, 0], X[:, 1], 
            c=y, 
            s=20, edgecolors="k")
plt.show()#mostra il plot sullo schermo 