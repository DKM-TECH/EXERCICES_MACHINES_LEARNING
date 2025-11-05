import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import networkx as nx
import plotly.graph_objects as go

# 1️⃣ Charger le dataset
data = pd.read_csv("groceries_dataset.csv")

# 2️⃣ Préparer les données
basket = (data.groupby(['Member_number', 'itemDescription'])['itemDescription']
          .count().unstack().fillna(0))
basket = basket.applymap(lambda x: 1 if x > 0 else 0)

# 3️⃣ Itemsets fréquents
frequent_itemsets = apriori(basket, min_support=0.02, use_colnames=True)

# 4️⃣ Générer les règles d'association
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)

# 5️⃣ Filtrer règles fortes
strong_rules = rules[(rules['confidence'] > 0.6) & (rules['lift'] > 1.2)]

# 6️⃣ Créer un graphe avec NetworkX
G = nx.DiGraph()

for _, row in strong_rules.iterrows():
    for antecedent in row['antecedents']:
        for consequent in row['consequents']:
            G.add_node(antecedent)
            G.add_node(consequent)
            G.add_edge(antecedent, consequent, weight=row['lift'], confidence=row['confidence'])

# 7️⃣ Position des nœuds
pos = nx.spring_layout(G, k=0.5, iterations=50)

# 8️⃣ Préparer les arêtes
edge_x = []
edge_y = []
edge_width = []

for edge in G.edges(data=True):
    x0, y0 = pos[edge[0]]
    x1, y1 = pos[edge[1]]
    edge_x.extend([x0, x1, None])
    edge_y.extend([y0, y1, None])
    edge_width.append(edge[2]['weight']*2)  # épaisseur proportionnelle au lift

edge_trace = go.Scatter(
    x=edge_x, y=edge_y,
    line=dict(width=1, color='#888'),
    hoverinfo='none',
    mode='lines',
    name='Lift des règles'
)

# 9️⃣ Préparer les nœuds
node_x = []
node_y = []
node_text = []
node_color = []

for node in G.nodes():
    x, y = pos[node]
    node_x.append(x)
    node_y.append(y)
    node_text.append(f"{node}<br>Degrés: {G.degree(node)}")
    node_color.append(G.degree(node))

node_trace = go.Scatter(
    x=node_x, y=node_y,
    mode='markers+text',
    text=node_text,
    textposition='top center',
    hoverinfo='text',
    marker=dict(
        showscale=True,
        colorscale='YlGnBu',
        color=node_color,
        size=20,
        colorbar=dict(title="Nombre de liens"),
        line=dict(width=2, color='black')
    ),
    name='Produits'
)

# 10️⃣ Créer la figure avec légendes
fig = go.Figure(data=[edge_trace, node_trace],
                layout=go.Layout(
                    title=dict(
                        text='<br>Règles d’association Apriori - Graphe interactif avec légendes',
                        font=dict(size=16)
                    ),
                    showlegend=True,
                    legend=dict(title='Éléments', x=1.05, y=1),
                    hovermode='closest',
                    margin=dict(b=20,l=5,r=150,t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                ))

fig.show()
