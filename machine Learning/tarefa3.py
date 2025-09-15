import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Carregar e organizar dados
data = np.loadtxt('/home/aquila/unifor/machine Learning/dados/aerogerador.dat')
X = data[:, 0].reshape(-1, 1)  # Velocidade do vento
y = data[:, 1]                 # Potência gerada

# Implementar regressão linear com mínimos quadrados ordinários
model = LinearRegression()
model.fit(X, y)

# Obter parâmetros estimados
beta_0 = model.intercept_  # Intercepto
beta_1 = model.coef_[0]    # Coeficiente angular

# Fazer predições
y_pred = model.predict(X)

# Calcular métricas
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

# Resultados
print("=== REGRESSÃO LINEAR - MÍNIMOS QUADRADOS ORDINÁRIOS ===")
print(f"Intercepto (β₀): {beta_0:.2f}")
print(f"Coeficiente angular (β₁): {beta_1:.2f}")
print(f"Equação: y = {beta_0:.2f} + {beta_1:.2f}x")
print(f"\nMétricas de avaliação:")
print(f"R²: {r2:.4f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")

# Visualização
plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.5, label='Dados observados')
plt.plot(X, y_pred, color='red', linewidth=2, label='Regressão linear')
plt.xlabel('Velocidade do vento (m/s)')
plt.ylabel('Potência gerada (kW)')
plt.title('Regressão Linear - Aerogerador')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()