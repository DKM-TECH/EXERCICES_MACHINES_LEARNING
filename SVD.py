import pandas as pd
from sklearn.decomposition import TruncatedSVD
import plotly.express as px

# 1️⃣ Charger le dataset
data = pd.read_csv("groceries_dataset.csv")

# 2️⃣ Créer la matrice transaction × produit (binaire)
basket = (data.groupby(['Member_number', 'itemDescription'])['itemDescription']
          .count().unstack().fillna(0))
basket = basket.applymap(lambda x: 1 if x > 0 else 0)

# 3️⃣ Appliquer SVD à 3 composantes
svd = TruncatedSVD(n_components=3, random_state=42)
components = svd.fit_transform(basket)
svd_df = pd.DataFrame(components, columns=['Comp1', 'Comp2', 'Comp3'])

# 4️⃣ Ajouter le total des articles pour couleur, taille et annotations
svd_df['total_items'] = basket.sum(axis=1).values
svd_df['transaction_id'] = basket.index

# 5️⃣ Identifier les transactions avec beaucoup d’articles (top 5%)
threshold = svd_df['total_items'].quantile(0.95)
svd_df['label'] = svd_df.apply(lambda row: row['transaction_id'] if row['total_items'] >= threshold else '', axis=1)

# 6️⃣ Visualisation interactive 3D avec légendes et annotations
fig = px.scatter_3d(
    svd_df,
    x='Comp1',
    y='Comp2',
    z='Comp3',
    color='total_items',
    size='total_items',
    hover_data={'transaction_id': True, 'total_items': True, 'Comp1': True, 'Comp2': True, 'Comp3': True},
    text='label',  # affiche les transactions importantes
    color_continuous_scale='Viridis',
    title='SVD 3D - Transactions Groceries Dataset (avec légendes et annotations)'
)

fig.update_layout(
    scene=dict(
        xaxis_title='Composante 1',
        yaxis_title='Composante 2',
        zaxis_title='Composante 3'
    ),
    coloraxis_colorbar=dict(title="Nombre d’articles")
)

fig.show()
