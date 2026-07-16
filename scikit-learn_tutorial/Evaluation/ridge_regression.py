from sklearn.linear_model import Ridge
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

ridge = Ridge(alpha=1.0)#la forza della regressione viene impostata a 1.0
ridge.fit(X_train, y_train)
y_pred = ridge.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse) # MSE---> mostra la performance del modello: ---> BASSO: accuratezza migliore
print("Coefficients:", ridge.coef_)# I coefficienti mostrano i pesi delle caratteristiche regolarizzate