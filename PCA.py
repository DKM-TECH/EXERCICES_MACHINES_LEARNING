import pandas as pd
from sklearn.decomposition import PCA
import plotly.express as px

# 1️⃣ Charger le dataset
data = pd.read_csv("groceries_dataset.csv")

# 2️⃣ Préparer la matrice transaction × produit
basket = (data.groupby(['Member_number', 'itemDescription'])['itemDescription']
          .count().unstack().fillna(0))
basket = basket.applymap(lambda x: 1 if x > 0 else 0)

# Optionnel : calculer la fréquence totale de chaque transaction pour la couleur
basket['total_items'] = basket.sum(axis=1)

# 3️⃣ Appliquer PCA 3 composantes
pca = PCA(n_components=3)
components = pca.fit_transform(basket.drop(columns=['total_items']))
pca_df = pd.DataFrame(components, columns=['PC1', 'PC2', 'PC3'])
pca_df['total_items'] = basket['total_items'].values

# 4️⃣ Visualisation interactive 3D
fig = px.scatter_3d(
    pca_df,
    x='PC1',
    y='PC2',
    z='PC3',
    color='total_items',           # couleur selon le nombre d’articles achetés
    color_continuous_scale='Viridis',
    size='total_items',            # taille selon nombre d’articles
    hover_data={'PC1': True, 'PC2': True, 'PC3': True, 'total_items': True},
    title='PCA 3D - Transactions Groceries Dataset'
)

fig.update_layout(
    scene=dict(
        xaxis_title='Composante principale 1',
        yaxis_title='Composante principale 2',
        zaxis_title='Composante principale 3'
    ),
    coloraxis_colorbar=dict(title="Nombre d’articles")
)

fig.show()
