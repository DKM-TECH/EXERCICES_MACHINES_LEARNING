import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Chargement du dataset
data = pd.read_csv("Mall_Customers.csv")

# Préparation des données
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

X = data[["Gender", "Age", "Annual Income (k$)"]]
y = data["Spending Score (1-100)"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modèle Ridge avec régularisation
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)

# Prédictions
y_pred = ridge.predict(X_test)

# Évaluation
print("MSE :", mean_squared_error(y_test, y_pred))
print("R² :", r2_score(y_test, y_pred))
print("Coefficients :", ridge.coef_)

#Visualisation de l’effet de λ (alpha)
import matplotlib.pyplot as plt
import numpy as np

alphas = np.logspace(-3, 3, 20)
scores = []

for a in alphas:
    ridge = Ridge(alpha=a)
    ridge.fit(X_train, y_train)
    scores.append(ridge.score(X_test, y_test))

plt.figure(figsize=(7,5))
plt.plot(alphas, scores, marker='o')
plt.xscale('log')
plt.title("Impact du paramètre de régularisation (alpha) sur la performance Ridge")
plt.xlabel("Valeur de alpha (log scale)")
plt.ylabel("Score R²")
plt.grid(True)
plt.show()
