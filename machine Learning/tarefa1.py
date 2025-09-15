import numpy as np
import matplotlib.pyplot as plt

# Carregar dados do aerogerador
data = np.loadtxt('/home/aquila/unifor/machine Learning/dados/aerogerador.dat')
X = data[:, 0].reshape(-1, 1)  # Velocidade do vento
y = data[:, 1]                 # Potência gerada

# Visualização inicial - Gráfico de espalhamento
plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.7, color='blue')
plt.xlabel('Velocidade do Vento (m/s)')
plt.ylabel('Potência Gerada (kW)')
plt.title('Gráfico de Espalhamento - Aerogerador: Velocidade vs Potência')
plt.grid(True, alpha=0.3)
plt.show()

# Análise estatística básica
print("=== ANÁLISE INICIAL DOS DADOS ===")
print(f"Correlação entre velocidade e potência: {np.corrcoef(X.flatten(), y)[0,1]:.3f}")
print(f"Velocidade média: {np.mean(X):.3f} m/s")
print(f"Desvio padrão velocidade: {np.std(X):.3f} m/s")
print(f"Potência média: {np.mean(y):.3f} kW")
print(f"Desvio padrão potência: {np.std(y):.3f} kW")
print(f"Número de observações: {len(X)}")
print(f"Faixa de velocidade: {np.min(X):.1f} - {np.max(X):.1f} m/s")
print(f"Faixa de potência: {np.min(y):.0f} - {np.max(y):.0f} kW")

print("\n=== DISCUSSÃO SOBRE CARACTERÍSTICAS DO MODELO ===")
print("""
CARACTERÍSTICAS NECESSÁRIAS PARA MODELAR AEROGERADOR:

1. RELAÇÃO NÃO-LINEAR:
   - Curva característica: potência zero em baixas velocidades
   - Crescimento rápido na faixa operável (3-8 m/s)
   - Saturação/limitação em altas velocidades

2. COMPORTAMENTO FÍSICO:
   - Velocidade de partida (~3 m/s): início da geração
   - Potência nominal: patamar máximo sustentável
   - Corte de segurança: proteção em ventos extremos

3. TRATAMENTO DE OUTLIERS:
   - Dados com potência zero podem ser paradas programáticas
   - Valores atípicos podem indicar falhas ou manutenção

4. SEGMENTAÇÃO POR REGIÃO:
   - Região 1: Velocidade < 3 m/s (potência ~0)
   - Região 2: 3-7 m/s (crescimento exponencial)
   - Região 3: >7 m/s (controle de potência)

5. CONSIDERAÇÕES PRÁTICAS:
   - Modelo deve ser robusto à variabilidade do vento
   - Interpretação física dos parâmetros
   - Capacidade preditiva para otimização energética

ANÁLISE DOS DADOS DO AEROGERADOR:
- Relação claramente não-linear entre velocidade e potência
- Concentração de dados na faixa operacional (6-8.7 m/s)
- Variabilidade alta devido à natureza estocástica do vento
""")