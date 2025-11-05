import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

# ================================
# 1. Chargement du dataset
# ================================
data = pd.read_csv("Mall_Customers.csv")

# Encodage du genre (Male/Female -> 0/1)
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

# ================================
# 2. Définition des variables X et y
# ================================
# Variables explicatives
X = data[["Gender", "Age", "Annual Income (k$)"]]
# Variable cible
y = data["Spending Score (1-100)"]

# ================================
# 3. Grid Search sur Ridge Regression
# ================================
ridge = Ridge()

# Grille de valeurs de alpha à tester
params = {'alpha': [0.01, 0.1, 1, 10, 100]}

# Validation croisée (5 folds)
grid = GridSearchCV(ridge, params, cv=5, scoring='r2',n_jobs=1)

# Entraînement
grid.fit(X, y)

# ================================
# 4. Résultats
# ================================
print("✅ Meilleur paramètre trouvé :", grid.best_params_)
print("✅ Meilleure performance moyenne (R²) :", grid.best_score_)
