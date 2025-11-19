import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
import numpy as np

# Etapa 1: Exploração de Dados
print("=== Etapa 1: Exploração de Dados ===")
df = pd.read_csv('consumo_energia_full.csv')
print(df.head())
print(df.describe())

df.hist(bins=20, figsize=(10, 8))
plt.suptitle('Histogramas das Variáveis')
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.scatterplot(data=df, x='x1', y='y', ax=axes[0])
sns.scatterplot(data=df, x='x2', y='y', ax=axes[1])
sns.scatterplot(data=df, x='x3', y='y', ax=axes[2])
plt.show()

# Etapa 2: Pré-processamento
print("\n=== Etapa 2: Pré-processamento ===")
X = df[['x1', 'x2', 'x3']]
y = df['y']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Tamanho treino: {len(X_train)}, Teste: {len(X_test)}")

# >>> CRIAÇÃO DO TREINO/VALIDAÇÃO (10% DO TREINO) <<<
X_train2, X_val, y_train2, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42
)

# Etapa 3: Construção da Rede Neural
print("\n=== Etapa 3: Construção da Rede Neural ===")
epochs = 300
patience = 10
best_val_loss = np.inf
patience_counter = 0

train_losses = []
val_losses = []

model = MLPRegressor(
    hidden_layer_sizes=(10,),
    activation='relu',
    solver='adam',
    max_iter=1,
    warm_start=True,
    random_state=42
)

# Etapa 4: Treinamento e Validação
print("\n=== Etapa 4: Treinamento e Validação ===")

for epoch in range(epochs):
    model.fit(X_train2, y_train2)

    pred_train = model.predict(X_train2)
    pred_val = model.predict(X_val)

    train_loss = mean_squared_error(y_train2, pred_train)
    val_loss = mean_squared_error(y_val, pred_val)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Época {epoch+1}/{epochs} - Loss Treino: {train_loss:.4f} - Loss Validação: {val_loss:.4f}")

    # EARLY STOPPING
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_model = model
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print("Early stopping ativado!")
        break

# Restaurar melhor modelo
model = best_model

# PLOT DA CURVA DE PERDA
plt.plot(train_losses, label="Treino")
plt.plot(val_losses, label="Validação")
plt.title("Curvas de Perda (MSE)")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Etapa 5: Avaliação
print("\n=== Etapa 5: Avaliação ===")

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE: {mse}")
print(f"MAE: {mae}")
print(f"R²: {r2}")

plt.scatter(y_test, y_pred)
plt.xlabel('y_real')
plt.ylabel('y_previsto')
plt.title('Real vs Previsto')
plt.show()

residuos = y_pred - y_test.values
plt.hist(residuos, bins=20)
plt.title('Distribuição dos Resíduos')
plt.show()

print("\n=== Fim ===")
