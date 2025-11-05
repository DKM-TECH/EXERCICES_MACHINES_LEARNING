# ===========================================================
# Évaluation du modèle et Métriques dérivées
# Modèle : Ridge Regression
# Dataset : Mall_Customers.csv
# ===========================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===========================
# 1. Chargement du dataset
# ===========================
data = pd.read_csv("Mall_Customers.csv")

# Encodage de la variable "Gender"
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

# Sélection des variables
X = data[["Gender", "Age", "Annual Income (k$)"]]
y = data["Spending Score (1-100)"]

# Standardisation (important pour Ridge)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Séparation en train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# ===========================
# 2. Entraînement du modèle
# ===========================
model = Ridge(alpha=10)  # (choix issu de la courbe de validation)
model.fit(X_train, y_train)

# Prédictions
y_pred = model.predict(X_test)

# ===========================
# 3. Calcul des métriques
# ===========================
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("=== Évaluation du modèle Ridge ===")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.3f}")

# ===========================
# 4. Visualisations
# ===========================

# ---- A. Comparaison Réel vs Prédit ----
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, color="royalblue", edgecolors="k")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
plt.title("Ridge Regression - Réel vs Prédit")
plt.xlabel("Valeurs réelles")
plt.ylabel("Valeurs prédites")
plt.grid(True)
plt.show()

# ---- B. Résidus ----
residuals = y_test - y_pred
plt.figure(figsize=(8,5))
plt.hist(residuals, bins=20, color="lightcoral", edgecolor="k", alpha=0.7)
plt.title("Distribution des résidus")
plt.xlabel("Erreur (y_test - y_pred)")
plt.ylabel("Fréquence")
plt.grid(True)
plt.show()

# ---- C. Barres des métriques ----
metrics = {"MAE": mae, "MSE": mse, "RMSE": rmse}
plt.figure(figsize=(6,4))
plt.bar(metrics.keys(), metrics.values(), color=["#4CAF50", "#2196F3", "#FF9800"])
plt.title("Métriques de performance - Ridge Regression")
plt.ylabel("Valeur")
plt.grid(axis="y", alpha=0.3)
plt.show()
