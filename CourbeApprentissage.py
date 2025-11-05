# =====================================================
# Courbe d'apprentissage (Learning Curve)
# Modèle : Ridge Regression (L2)
# Dataset : Mall_Customers.csv
# =====================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ===========================
# 1. Chargement du dataset
# ===========================
data = pd.read_csv("Mall_Customers.csv")

# Encodage de la variable "Gender"
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

# Variables explicatives et cible
X = data[["Gender", "Age", "Annual Income (k$)"]]
y = data["Spending Score (1-100)"]

# ===========================
# 2. Définition du modèle Ridge
# ===========================
model = Ridge(alpha=1.0)

# ===========================
# 3. Calcul des courbes d'apprentissage
# ===========================
train_sizes, train_scores, test_scores = learning_curve(
    estimator=model,
    X=X,
    y=y,
    train_sizes=np.linspace(0.1, 1.0, 10),  # 10 points de 10% à 100% des données
    cv=5,
    scoring='r2',
    n_jobs=-1
)

# Moyenne et écart-type pour les 5 plis de validation
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

# ===========================
# 4. Visualisation
# ===========================
plt.figure(figsize=(8,6))
plt.plot(train_sizes, train_mean, 'o-', color="blue", label="Score entraînement")
plt.plot(train_sizes, test_mean, 'o-', color="red", label="Score validation")

# Zones d’incertitude (± écart-type)
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, color="blue", alpha=0.1)
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, color="red", alpha=0.1)

plt.title("Courbe d'apprentissage - Ridge Regression", fontsize=14)
plt.xlabel("Taille de l'ensemble d'entraînement")
plt.ylabel("Score R²")
plt.legend(loc="best")
plt.grid(True)
plt.show()
