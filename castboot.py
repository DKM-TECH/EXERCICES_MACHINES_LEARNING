
#Comme on travaillé sur Titanic, pour la régression il faut un target numérique. Par exemple, on peut prédire le tarif du billet (Fare) en fonction de l’âge, de la classe, du sexe, etc
# =====================================
# 📦 Import des bibliothèques
# =====================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# =====================================
# 📥 Chargement des données
# =====================================
data = pd.read_csv("titanic.csv")

# Supprimer les colonnes inutiles
data = data.drop(['Name', 'Ticket', 'Cabin'], axis=1)

# Gérer les valeurs manquantes
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# Target : prédire le tarif du billet
y = data['Fare']

# Features
X = data.drop(['Fare'], axis=1)

# Catégorisation des colonnes
categorical_features = ['Sex', 'Pclass', 'SibSp', 'Parch', 'Embarked']

# =====================================
# ⚙️ Division train/test
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================
# 🤖 CatBoostRegressor
# =====================================
model = CatBoostRegressor(
    iterations=500,
    learning_rate=0.1,
    depth=6,
    cat_features=categorical_features,
    verbose=100
)

# Entraînement
model.fit(X_train, y_train)

# Prédictions
y_pred = model.predict(X_test)

# =====================================
# 📊 Évaluation
# =====================================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("✅ Mean Squared Error :", mse)
print("✅ R² Score :", r2)

# =====================================
# 🎨 Visualisation
# =====================================
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.6, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Fare réel")
plt.ylabel("Fare prédit")
plt.title("🔮 CatBoostRegressor : Prédictions vs Réel")
plt.show()
