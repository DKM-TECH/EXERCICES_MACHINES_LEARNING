# =====================================
#⚠️ Remarque : La survie est une variable binaire (0 ou 1), donc techniquement c’est un problème de classification. Utiliser la régression linéaire donnera une approximation continue de la probabilité de survie, mais ce n’est pas idéal pour
#prédire strictement 0 ou 1. On pourra quand même visualiser la tendance
# ##📦 Import des bibliothèques
# =====================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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
# ⚙️ Préparation pour la régression linéaire
# =====================================
# On prend Age et Fare pour visualiser facilement
X = data[['Age', 'Fare']]
y = data['Survived']

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Division train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =====================================
# 🤖 Modèle de régression linéaire
# =====================================
model = LinearRegression()
model.fit(X_train, y_train)

# Prédictions
y_pred = model.predict(X_test)

# Évaluation
print("✅ Mean Squared Error :", mean_squared_error(y_test, y_pred))
print("✅ R² score :", r2_score(y_test, y_pred))

# =====================================
# 🌈 Visualisation des prédictions
# =====================================
plt.figure(figsize=(10,6))

# Tracer les points réels
plt.scatter(X_scaled[:, 0], y, color='blue', alpha=0.5, label='Réel (Survived)')

# Tracer les prédictions de régression
plt.scatter(X_scaled[:, 0], model.predict(X_scaled), color='red', alpha=0.5, label='Prédiction linéaire')

plt.title("Régression linéaire : Âge vs Probabilité de survie")
plt.xlabel("Âge (normalisé)")
plt.ylabel("Survie (0 ou 1)")
plt.legend()
plt.show()
