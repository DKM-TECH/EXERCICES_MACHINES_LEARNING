# =====================================
# 📦 Import des bibliothèques
# =====================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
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
# ⚙️ Préparation pour LGBM
# =====================================
# On choisit Age et Fare pour visualisation facile
X = data[['Age', 'Fare']]
y = data['Survived']

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Division train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Conversion explicite en numpy pour éviter le warning
X_train_np = np.array(X_train)
X_test_np = np.array(X_test)
y_train_np = np.array(y_train)
y_test_np = np.array(y_test)

# =====================================
# 🤖 LGBMClassifier
# =====================================
model = LGBMClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
model.fit(X_train_np, y_train_np)

# Prédictions
y_pred = model.predict(X_test_np)

# Évaluation
print("✅ Accuracy :", accuracy_score(y_test_np, y_pred))
print("\n📊 Rapport de classification :\n", classification_report(y_test_np, y_pred))

# =====================================
# 🌈 Visualisation de la frontière de décision
# =====================================
plt.figure(figsize=(10,6))

# Grille pour visualisation
x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))

# Prédiction sur la grille (numpy array)
grid = np.c_[xx.ravel(), yy.ravel()]
Z = model.predict(grid)
Z = Z.reshape(xx.shape)

# Frontière de décision
plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')

# Points réels
sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 1], hue=y, palette='coolwarm', edgecolor='k')

plt.title("🌟 Frontière de décision LightGBM (Age vs Fare)")
plt.xlabel("Âge (normalisé)")
plt.ylabel("Tarif du billet (normalisé)")
plt.show()
