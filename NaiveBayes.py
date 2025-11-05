# =====================================
# 📦 Import des bibliothèques
# =====================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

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
# 🎨 Visualisations exploratoires
# =====================================
plt.figure(figsize=(6,4))
sns.countplot(data=data, x='Sex', hue='Survived', palette='Set2')
plt.title("Survie selon le sexe")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(data=data, x='Pclass', hue='Survived', palette='muted')
plt.title("Survie selon la classe")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(data=data, x='Age', hue='Survived', bins=30, kde=True, palette='coolwarm')
plt.title("Distribution de l'âge selon la survie")
plt.show()

# =====================================
# ⚙️ Préparation pour le modèle GaussianNB
# =====================================
# On choisit deux variables pour la visualisation : Age & Fare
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
# 🤖 Entraînement du modèle GaussianNB
# =====================================
model = GaussianNB()
model.fit(X_train, y_train)

# Prédictions
y_pred = model.predict(X_test)

# Évaluation
print("✅ Accuracy :", accuracy_score(y_test, y_pred))
print("\n📊 Rapport de classification :\n", classification_report(y_test, y_pred))

# =====================================
# 🌈 Visualisation de la frontière de décision
# =====================================
plt.figure(figsize=(10,6))

# Grille de points pour la visualisation
x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))

# Prédiction sur la grille
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Frontière de décision
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')

# Points réels
sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 1], hue=y, palette='coolwarm', edgecolor='k')

plt.title("🌊 Frontière de décision GaussianNB (Age vs Fare)")
plt.xlabel("Âge (normalisé)")
plt.ylabel("Tarif du billet (normalisé)")
plt.show()
