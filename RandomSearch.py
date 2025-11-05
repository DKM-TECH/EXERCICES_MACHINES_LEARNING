# ===========================================
# ⚙️  Optimisation par Random Search
# Dataset : Mall_Customers.csv
# Méthodes : Régression Linéaire, Ridge, Lasso
# ===========================================

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score
from scipy.stats import uniform

# ================================
# 1. Chargement et préparation du dataset
# ================================
data = pd.read_csv("Mall_Customers.csv")

# Encodage du genre
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

# Variables explicatives (X) et cible (y)
X = data[["Gender", "Age", "Annual Income (k$)"]]
y = data["Spending Score (1-100)"]

# Séparation en train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ================================
# 2. Régression Linéaire simple
# ================================
lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
y_pred_lin = lin_model.predict(X_test)
r2_lin = r2_score(y_test, y_pred_lin)

# ================================
# 3. Ridge Regression avec Random Search
# ================================
ridge = Ridge()

# Distribution de recherche aléatoire
param_dist_ridge = {'alpha': uniform(0.001, 100)}  # alpha entre 0.001 et 100

random_ridge = RandomizedSearchCV(
    ridge,
    param_distributions=param_dist_ridge,
    n_iter=10,             # nombre d'essais aléatoires
    cv=5,
    scoring='r2',
    random_state=42,
    n_jobs=-1
)

random_ridge.fit(X_train, y_train)

best_ridge = random_ridge.best_estimator_
y_pred_ridge = best_ridge.predict(X_test)
r2_ridge = r2_score(y_test, y_pred_ridge)

# ================================
# 4. Lasso Regression avec Random Search
# ================================
lasso = Lasso()

param_dist_lasso = {'alpha': uniform(0.0001, 1)}  # alpha entre 0.0001 et 1

random_lasso = RandomizedSearchCV(
    lasso,
    param_distributions=param_dist_lasso,
    n_iter=10,
    cv=5,
    scoring='r2',
    random_state=42,
    n_jobs=-1
)

random_lasso.fit(X_train, y_train)

best_lasso = random_lasso.best_estimator_
y_pred_lasso = best_lasso.predict(X_test)
r2_lasso = r2_score(y_test, y_pred_lasso)

# ================================
# 5. Affichage des résultats
# ================================
print("=== Comparaison des modèles ===")
print(f"Régression Linéaire R² : {r2_lin:.3f}")
print(f"Ridge (Random Search, alpha={random_ridge.best_params_['alpha']:.4f}) R² : {r2_ridge:.3f}")
print(f"Lasso (Random Search, alpha={random_lasso.best_params_['alpha']:.4f}) R² : {r2_lasso:.3f}")

# ================================
# 6. Visualisation comparative
# ================================
models = ['Linéaire', 'Ridge (Random)', 'Lasso (Random)']
scores = [r2_lin, r2_ridge, r2_lasso]

plt.figure(figsize=(8,5))
plt.bar(models, scores, color=['skyblue', 'salmon', 'lightgreen'])
plt.title("Comparaison des modèles (R² sur test set)", fontsize=14)
plt.ylabel("Score R²")
plt.ylim(0, 1)
for i, v in enumerate(scores):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=11)
plt.show()
