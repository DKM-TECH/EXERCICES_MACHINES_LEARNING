# ================================
# OPTIMISATION + VISUALISATION
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve, validation_curve, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, mean_squared_error
from mpl_toolkits.mplot3d import Axes3D

# ================================
# 1. Chargement du dataset
# ================================
data = pd.read_csv("Mall_Customers.csv")

# Encodage du genre
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

# Sélection des variables
X = data[["Age", "Annual Income (k$)"]]
y = data["Spending Score (1-100)"]

# Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ================================
# 2. Modèle de régression linéaire
# ================================
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Évaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE : {mse:.2f}")
print(f"R² : {r2:.2f}")

# ================================
# 3. COURBE D'APPRENTISSAGE
# ================================
train_sizes, train_scores, test_scores = learning_curve(
    model, X, y, cv=5, scoring='r2', n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10)
)

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8,5))
plt.plot(train_sizes, train_mean, label="Score d'entraînement", marker='o')
plt.plot(train_sizes, test_mean, label="Score de validation", marker='o')
plt.title("Courbe d'apprentissage - Régression Linéaire")
plt.xlabel("Taille de l'échantillon d'entraînement")
plt.ylabel("Score R²")
plt.legend()
plt.grid(True)
plt.show()

# ================================
# 4. COURBE DE VALIDATION (Ridge)
# ================================
alphas = np.logspace(-3, 2, 10)
train_scores, test_scores = validation_curve(
    Ridge(), X, y, param_name="alpha", param_range=alphas, cv=5, scoring="r2"
)

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8,5))
plt.semilogx(alphas, train_mean, label="Entraînement", marker='o')
plt.semilogx(alphas, test_mean, label="Validation", marker='o')
plt.title("Courbe de validation - Régression Ridge")
plt.xlabel("Valeur du paramètre alpha")
plt.ylabel("Score R²")
plt.legend()
plt.grid(True)
plt.show()

# ================================
# 5. VISUALISATION 3D DU MODELE
# ================================
fig = plt.figure(figsize=(10,6))
ax = fig.add_subplot(111, projection='3d')

# Points réels
ax.scatter(X["Age"], X["Annual Income (k$)"], y, c='blue', label='Données réelles')

# Prédictions sur une grille
x_surf, y_surf = np.meshgrid(
    np.linspace(X["Age"].min(), X["Age"].max(), 50),
    np.linspace(X["Annual Income (k$)"].min(), X["Annual Income (k$)"].max(), 50)
)
z_pred = model.predict(np.column_stack((x_surf.ravel(), y_surf.ravel())))
z_pred = z_pred.reshape(x_surf.shape)

# Surface du modèle
ax.plot_surface(x_surf, y_surf, z_pred, color='orange', alpha=0.5, label='Modèle')

# Étiquettes
ax.set_xlabel("Age")
ax.set_ylabel("Revenu Annuel (k$)")
ax.set_zlabel("Spending Score (1-100)")
ax.set_title("Visualisation 3D du modèle de régression")
plt.legend()
plt.show()
