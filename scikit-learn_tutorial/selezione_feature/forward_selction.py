from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import train_test_split

# Load sample data
X, y = load_iris(return_X_y=True) #carica il dataset iris
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)#splitta il dataset in dati di train (70%) e dati di test (30%)

# Define model
model = LogisticRegression(max_iter=1000)#definisce un modello di LogisticRegression

# Forward selection
sfs = SequentialFeatureSelector(model, n_features_to_select=2, direction='forward') #utilizza la forward sequential feature selection per prendere le 2 features migliori
sfs.fit(X_train, y_train)#allena il selettore di features sui dati di training

# Selected features
print("Selected features:", sfs.get_support()) #stampa le features selezionatesele