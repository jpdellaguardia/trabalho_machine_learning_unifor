import numpy as np

# Carregar dados do aerogerador
data = np.loadtxt('/home/aquila/unifor/machine Learning/dados/aerogerador.dat')

# Organizar dados em matriz X (variáveis regressoras) e vetor y (variável dependente)
X = data[:, 0].reshape(-1, 1)  # Matriz RN×p (N observações, p=1 variável)
y = data[:, 1].reshape(-1, 1)  # Vetor RN×1 (N observações)

# Verificar dimensões
print("=== ORGANIZAÇÃO DOS DADOS ===")
print(f"Dimensão da matriz X (variáveis regressoras): {X.shape}")
print(f"Dimensão do vetor y (variável dependente): {y.shape}")
print(f"Número de observações (N): {X.shape[0]}")
print(f"Número de variáveis regressoras (p): {X.shape[1]}")

# Exibir primeiras observações
print("\n=== PRIMEIRAS 5 OBSERVAÇÕES ===")
print("X (velocidade)  |  y (potência)")
print("-" * 30)
for i in range(5):
    print(f"{X[i,0]:8.1f}      |  {y[i,0]:8.0f}")