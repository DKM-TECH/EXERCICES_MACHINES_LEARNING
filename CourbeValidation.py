# =====================================================
# Courbe de Validation (Validation Curve)
# Modèle : Ridge Regression (L2)
# Dataset : Mall_Customers.csv
# =====================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import validation_curve
from sklearn.linear_model import Ridge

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
model = Ridge()

# ===========================
# 3. Calcul de la courbe de validation
# ===========================
# Valeurs d'alpha testées (sur échelle logarithmique)
param_range = np.logspace(-3, 3, 20)

train_scores, test_scores = validation_curve(
    estimator=model,
    X=X,
    y=y,
    param_name="alpha",     # Hyperparamètre étudié
    param_range=param_range,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

# Moyennes et écarts-types
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

# ===========================
# 4. Visualisation
# ===========================
plt.figure(figsize=(8,6))
plt.semilogx(param_range, train_mean, label="Score d'entraînement", color="blue", marker='o')
plt.semilogx(param_range, test_mean, label="Score de validation", color="red", marker='o')

plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, color="blue", alpha=0.1)
plt.fill_between(param_range, test_mean - test_std, test_mean + test_std, color="red", alpha=0.1)

plt.title("Courbe de validation - Ridge Regression", fontsize=14)
plt.xlabel("Valeur de alpha (régularisation)")
plt.ylabel("Score R²")
plt.legend(loc="best")
plt.grid(True)
plt.show()
