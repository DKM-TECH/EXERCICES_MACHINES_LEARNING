#importation de bibliothèques 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

#Chargement et préparation des données
# Charger le dataset
data = pd.read_csv("Mall_Customers.csv")

# Encodage du genre
le = LabelEncoder()
data['Gender'] = le.fit_transform(data['Gender'])  # Male=1, Female=0

# Variables : on prédit le Spending Score à partir du revenu annuel
X = data[['Annual Income (k$)']].values
y = data['Spending Score (1-100)'].values

# Normalisation
X = (X - np.mean(X)) / np.std(X)
y = (y - np.mean(y)) / np.std(y)

# Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ajout d'une colonne de biais
X_train_b = np.c_[np.ones((len(X_train), 1)), X_train]
X_test_b = np.c_[np.ones((len(X_test), 1)), X_test]

# Mise en forme
y_train = y_train.reshape(-1, 1)
y_test = y_test.reshape(-1, 1)

#Fonction de coût
def compute_cost(X, y, theta):
    m = len(y)
    predictions = X.dot(theta)
    cost = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
    return cost

#Descente de gradient classique
def gradient_descent(X, y, theta, lr, iterations):
    m = len(y)
    cost_history = []

    for i in range(iterations):
        predictions = X.dot(theta)
        gradients = (1/m) * X.T.dot(predictions - y)
        theta -= lr * gradients
        cost_history.append(compute_cost(X, y, theta))
    return theta, cost_history

#Momentum
def gradient_descent_momentum(X, y, theta, lr, iterations, beta=0.9):
    m = len(y)
    v = np.zeros_like(theta)
    cost_history = []

    for i in range(iterations):
        predictions = X.dot(theta)
        gradients = (1/m) * X.T.dot(predictions - y)
        v = beta * v + (1 - beta) * gradients
        theta -= lr * v
        cost_history.append(compute_cost(X, y, theta))
    return theta, cost_history

#RMSProp
def gradient_descent_rmsprop(X, y, theta, lr, iterations, beta=0.9, epsilon=1e-8):
    m = len(y)
    Eg2 = np.zeros_like(theta)
    cost_history = []

    for i in range(iterations):
        predictions = X.dot(theta)
        gradients = (1/m) * X.T.dot(predictions - y)
        Eg2 = beta * Eg2 + (1 - beta) * gradients**2
        theta -= lr * gradients / (np.sqrt(Eg2) + epsilon)
        cost_history.append(compute_cost(X, y, theta))
    return theta, cost_history

#Adam (Adaptive Moment Estimation)
def gradient_descent_adam(X, y, theta, lr, iterations, beta1=0.9, beta2=0.999, epsilon=1e-8):
    m = len(y)
    m_t = np.zeros_like(theta)
    v_t = np.zeros_like(theta)
    cost_history = []

    for t in range(1, iterations + 1):
        predictions = X.dot(theta)
        gradients = (1/m) * X.T.dot(predictions - y)

        # Moments
        m_t = beta1 * m_t + (1 - beta1) * gradients
        v_t = beta2 * v_t + (1 - beta2) * (gradients ** 2)

        # Biais corrigé
        m_hat = m_t / (1 - beta1 ** t)
        v_hat = v_t / (1 - beta2 ** t)

        # Mise à jour
        theta -= lr * m_hat / (np.sqrt(v_hat) + epsilon)

        cost_history.append(compute_cost(X, y, theta))
    return theta, cost_history

#Exécution et comparaison
# Paramètres communs
iterations = 300
lr = 0.05
theta_init = np.zeros((2, 1))

# Entraînement avec les 4 optimiseurs
theta_gd, cost_gd = gradient_descent(X_train_b, y_train, theta_init.copy(), lr, iterations)
theta_mom, cost_mom = gradient_descent_momentum(X_train_b, y_train, theta_init.copy(), lr, iterations)
theta_rms, cost_rms = gradient_descent_rmsprop(X_train_b, y_train, theta_init.copy(), lr, iterations)
theta_adam, cost_adam = gradient_descent_adam(X_train_b, y_train, theta_init.copy(), lr, iterations)

# Affichage des coûts finaux
print("Coût final (GD)     :", cost_gd[-1])
print("Coût final (Momentum):", cost_mom[-1])
print("Coût final (RMSProp):", cost_rms[-1])
print("Coût final (Adam)   :", cost_adam[-1])

#Visualisation de la convergence
plt.figure(figsize=(8,6))
plt.plot(cost_gd, label='Gradient Descent', color='blue')
plt.plot(cost_mom, label='Momentum', color='orange')
plt.plot(cost_rms, label='RMSProp', color='green')
plt.plot(cost_adam, label='Adam', color='red')
plt.title("Comparaison des optimiseurs (Régression Linéaire)")
plt.xlabel("Itérations")
plt.ylabel("Coût (MSE)")
plt.legend()
plt.grid(True)
plt.show()

#Visualisation des droites de régression
plt.figure(figsize=(8,5))
plt.scatter(X_train, y_train, color='gray', alpha=0.6, label="Données réelles")

x_line = np.linspace(X_train.min(), X_train.max(), 100).reshape(-1,1)
x_line_b = np.c_[np.ones((len(x_line),1)), x_line]

plt.plot(x_line, x_line_b.dot(theta_gd), 'b--', label='GD')
plt.plot(x_line, x_line_b.dot(theta_mom), 'orange', label='Momentum')
plt.plot(x_line, x_line_b.dot(theta_rms), 'g--', label='RMSProp')
plt.plot(x_line, x_line_b.dot(theta_adam), 'r-', label='Adam')

plt.title("Régression linéaire avec différents optimiseurs")
plt.xlabel("Revenu annuel (normalisé)")
plt.ylabel("Score de dépense (normalisé)")
plt.legend()
plt.grid(True)
plt.show()

