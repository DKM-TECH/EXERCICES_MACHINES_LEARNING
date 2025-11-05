# ==============================================
# 🎯 K-Means avec visualisation + légendes
# Dataset : Mall_Customers.csv
# ==============================================

# 1. Import des bibliothèques
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D

# 2. Chargement du dataset
data = pd.read_csv("Mall_Customers.csv")
print("Aperçu du dataset :")
print(data.head())

# 3. Sélection des variables pertinentes
X = data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# 4. Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Méthode du coude (pour choisir K optimal)
inertia = []
K = range(1, 11)
for k in K:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K, inertia, 'bo-')
plt.title("Méthode du coude pour déterminer le nombre de clusters")
plt.xlabel("Nombre de clusters (K)")
plt.ylabel("Inertie")
plt.show()

# 6. Application du K-Means avec k=5
kmeans = KMeans(n_clusters=5, random_state=42)
labels = kmeans.fit_predict(X_scaled)
data['Cluster'] = labels

# 7. Couleurs et noms de clusters (facultatif mais utile)
colors = ['purple', 'orange', 'green', 'red', 'blue']
cluster_names = [
    "Cluster 0 : Revenu bas / Score bas",
    "Cluster 1 : Revenu haut / Score haut",
    "Cluster 2 : Revenu moyen / Score moyen",
    "Cluster 3 : Revenu haut / Score bas",
    "Cluster 4 : Jeunes dépensiers"
]

# 8. Visualisation 2D avec légende
plt.figure(figsize=(8,6))
for i in range(5):
    plt.scatter(
        data[data['Cluster'] == i]['Annual Income (k$)'],
        data[data['Cluster'] == i]['Spending Score (1-100)'],
        s=80,
        c=colors[i],
        label=cluster_names[i]
    )

plt.title("Segmentation des clients (K-Means) — Vue 2D")
plt.xlabel("Revenu annuel (k$)")
plt.ylabel("Score de dépense (1-100)")
plt.legend(loc="best")
plt.grid(True)
plt.show()

# 9. Visualisation 3D avec légende
fig = plt.figure(figsize=(9,7))
ax = fig.add_subplot(111, projection='3d')

for i in range(5):
    ax.scatter(
        data[data['Cluster'] == i]['Age'],
        data[data['Cluster'] == i]['Annual Income (k$)'],
        data[data['Cluster'] == i]['Spending Score (1-100)'],
        c=colors[i],
        s=80,
        label=cluster_names[i]
    )

ax.set_xlabel("Âge")
ax.set_ylabel("Revenu annuel (k$)")
ax.set_zlabel("Score de dépense (1-100)")
ax.set_title("Segmentation des clients — Vue 3D (K-Means)")
ax.legend(loc='upper left')
plt.show()
