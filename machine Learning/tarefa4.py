import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Carregar e organizar dados
data = np.loadtxt('/home/aquila/unifor/machine Learning/dados/aerogerador.dat')
X = data[:, 0].reshape(-1, 1)  # Velocidade do vento
y = data[:, 1]                 # Potência gerada

# Listas para armazenar métricas
mse_scores = []
mae_scores = []

# Validação por amostragem aleatória - 500 rodadas
n_rounds = 500
for i in range(n_rounds):
    # Particionamento 80% treino, 20% teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=i
    )
    
    # Treinar modelo
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predições no conjunto de teste
    y_pred = model.predict(X_test)
    
    # Calcular e armazenar métricas
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    mse_scores.append(mse)
    mae_scores.append(mae)

# Tabela de resultados
print("=== VALIDAÇÃO POR AMOSTRAGEM ALEATÓRIA (500 RODADAS) ===")

# Criar DataFrame para tabela formatada
resultados = pd.DataFrame({
    'Modelos': ['MSE', 'MAE'],
    'Média': [np.mean(mse_scores), np.mean(mae_scores)],
    'Desvio-Padrão': [np.std(mse_scores), np.std(mae_scores)],
    'Maior Valor': [np.max(mse_scores), np.max(mae_scores)],
    'Menor Valor': [np.min(mse_scores), np.min(mae_scores)]
})

print(resultados.round(2).to_string(index=False))

# Visualização das distribuições
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.hist(mse_scores, bins=30, alpha=0.7, color='blue')
ax1.set_xlabel('MSE')
ax1.set_ylabel('Frequência')
ax1.set_title('Distribuição do MSE (500 rodadas)')
ax1.grid(True, alpha=0.3)

ax2.hist(mae_scores, bins=30, alpha=0.7, color='green')
ax2.set_xlabel('MAE')
ax2.set_ylabel('Frequência')
ax2.set_title('Distribuição do MAE (500 rodadas)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()