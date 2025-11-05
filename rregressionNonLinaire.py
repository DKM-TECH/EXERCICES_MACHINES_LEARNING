
#On utilise Polynomial Regression, qui reste simple à visualiser en 2D pour deux variables (Age et Fare) et permet de modéliser les relations non linéaires
# =====================================
# 📦 Import des bibliothèques
# =====================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# =====================================
# 📥 Chargement et préparation des données
# =====================================
data = pd.read_csv("titanic.csv")

# Supprimer les colonnes inutiles
data = data.drop(['Name', 'Ticket', 'Cabin'], axis=1)

# Gérer les valeurs manquantes
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# Encoder les variables catégorielles
data['Sex'] = data['Sex'].map({'male': 1, 'female': 0})
data = pd.get_dummies(data, columns=['Embarked'], drop_first=True)

# =====================================
# ⚙️ Préparation pour la régression non-linéaire
# =====================================
# Variables pour visualisation
X = data[['Age', 'Fare']]
y = data['Survived']

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Génération des termes polynomiaux (degré 3)
poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X_scaled)

# Division train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)

# =====================================
# 🤖 Régression polynomiale
# =====================================
model = LinearRegression()
model.fit(X_train, y_train)

# Prédictions
y_pred = model.predict(X_test)

# Évaluation
print("✅ Mean Squared Error :", mean_squared_error(y_test, y_pred))
print("✅ R² score :", r2_score(y_test, y_pred))

# =====================================
# 🌈 Visualisation des prédictions (2D)
# =====================================
plt.figure(figsize=(10,6))

# Tracer les points réels
plt.scatter(X_scaled[:, 0], y, color='blue', alpha=0.5, label='Réel (Survived)')

# Tracer les prédictions du modèle
plt.scatter(X_scaled[:, 0], model.predict(poly.transform(X_scaled)), color='red', alpha=0.5, label='Prédiction polynomiale')

plt.title("Régression non-linéaire (Polynomial) : Âge vs Probabilité de survie")
plt.xlabel("Âge (normalisé)")
plt.ylabel("Survie (0 ou 1)")
plt.legend()
plt.show()
