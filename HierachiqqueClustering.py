# ==============================================
# 🎯 Hierarchical Clustering (avec légendes)
# Dataset : Mall_Customers.csv
# ==============================================

# 1️⃣ Import des bibliothèques
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from mpl_toolkits.mplot3d import Axes3D

# 2️⃣ Chargement du dataset
data = pd.read_csv("Mall_Customers.csv")
print("Aperçu du dataset :")
print(data.head())

# 3️⃣ Sélection des variables pertinentes
X = data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# 4️⃣ Normalisation des données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5️⃣ Construction du dendrogramme
plt.figure(figsize=(10, 6))
Z = linkage(X_scaled, method='ward')  # 'ward' = minimisation de la variance intra-cluster
dendrogram(Z)
plt.title("Dendrogramme — Clustering hiérarchique (méthode de Ward)")
plt.xlabel("Clients")
plt.ylabel("Distance euclidienne")
plt.show()

# 6️⃣ Choix du nombre de clusters (par observation du dendrogramme)
clusters = fcluster(Z, t=5, criterion='maxclust')  # ici on choisit 5 clusters
data['Cluster'] = clusters

# 7️⃣ Définir couleurs + noms personnalisés
colors = ['red', 'blue', 'green', 'orange', 'purple']
cluster_names = {
    1: "Cluster 1 : Dépenseurs modérés",
    2: "Cluster 2 : Jeunes gros dépensiers",
    3: "Cluster 3 : Revenu élevé / peu dépensiers",
    4: "Cluster 4 : Revenu faible / score bas",
    5: "Cluster 5 : Dépense moyenne / revenu moyen"
}

# 8️⃣ Visualisation 2D avec légende
plt.figure(figsize=(8,6))
for i, color in zip(sorted(data['Cluster'].unique()), colors):
    plt.scatter(
        data[data['Cluster'] == i]['Annual Income (k$)'],
        data[data['Cluster'] == i]['Spending Score (1-100)'],
        label=cluster_names[i],
        color=color,
        s=80
    )

plt.title("Segmentation des clients — Clustering Hiérarchique (Vue 2D)")
plt.xlabel("Revenu annuel (k$)")
plt.ylabel("Score de dépense (1-100)")
plt.legend(loc="best")
plt.grid(True)
plt.show()

# 9️⃣ Visualisation 3D avec légende
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

for i, color in zip(sorted(data['Cluster'].unique()), colors):
    cluster_data = data[data['Cluster'] == i]
    ax.scatter(
        cluster_data['Age'],
        cluster_data['Annual Income (k$)'],
        cluster_data['Spending Score (1-100)'],
        color=color,
        label=cluster_names[i],
        s=80
    )

ax.set_xlabel("Âge")
ax.set_ylabel("Revenu annuel (k$)")
ax.set_zlabel("Score de dépense (1-100)")
ax.set_title("Segmentation des clients — Clustering Hiérarchique (Vue 3D)")
ax.legend(loc='upper left')
plt.show()

# 🔟 Distribution des clients par cluster
print("\nRépartition des clients par cluster :")
print(data['Cluster'].value_counts())
