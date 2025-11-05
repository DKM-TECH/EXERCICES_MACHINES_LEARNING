import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn import tree

# 🔹 1. Charger le dataset
data = pd.read_csv("titanic.csv")

# 🔹 2. Supprimer les colonnes inutiles
# (ces colonnes sont textuelles et n’apportent pas de valeur prédictive directe)
data = data.drop(['Name', 'Ticket', 'Cabin'], axis=1)

# 🔹 3. Gérer les valeurs manquantes
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# 🔹 4. Encoder les colonnes catégorielles (transformer texte → nombres)
data['Sex'] = data['Sex'].map({'male': 1, 'female': 0})
data = pd.get_dummies(data, columns=['Embarked'], drop_first=True)

# 🔹 5. Séparer les features (X) et la cible (y)
X = data.drop('Survived', axis=1)
y = data['Survived']

# 🔹 6. Diviser en jeu d’entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔹 7. Créer et entraîner le modèle Decision Tree
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 🔹 8. Prédictions et évaluation
y_pred = model.predict(X_test)

print("✅ Accuracy :", accuracy_score(y_test, y_pred))
print("\n📊 Rapport de classification :\n", classification_report(y_test, y_pred))



plt.figure(figsize=(20,10))
tree.plot_tree(model, feature_names=X.columns, class_names=['Not Survived', 'Survived'], filled=True)
plt.show()