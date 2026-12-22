# %%
import pandas as pd
import numpy as np
from scipy.optimize import minimize

# 1. LEITURA DIRETA DO EXCEL
ficheiro = 'Challenge - 2026 - Ano T_1 - Campeonato.xlsx'
df_precos = pd.read_excel(ficheiro, sheet_name='Preços - Ano T_0').dropna(subset=['Ano', 'Dia Útil'])

colunas_ativos = [
    'FORT', 'LMAG', 'VOLT', 'AUTO', 'CAMP', 'PETN', 'MMIN',
    'Índice Bolsa EW (pontos)', 'Renda Fixa - Pós (1 ano)',
    'Renda Fixa - Pré (5 anos)', 'Renda Fixa - IPCA (2 anos)',
    'Renda Fixa - IPCA (10 anos)', 'Fundo Imobiliário',
    'Índice Bolsa Estrangeira', 'FIDC',
    'Valor da Margem de Garantia - Futuro Comprado'
]

# Matriz de retornos diários históricos e Matriz de covariância anualizada (252 dias)
precos = df_precos[colunas_ativos]
retornos_diarios = precos.pct_change().dropna()
cov_anual = retornos_diarios.cov(ddof=1).values * 252

# 2. INPUTS DA RODADA COM BASE NAS NOTÍCIAS (Ajustado de acordo com as projeções macro)
taxa_sem_risco = 0.025201  # Atualizar com a TLR projetada pelo macro 

retornos_esperados_rodada = {
    'FORT': 0.0211,
    'LMAG': 0.0992,
    'VOLT': 0.1128,
    'AUTO': 0.1348,
    'CAMP': 0.0312,
    'PETN': 0.1805,
    'MMIN': 0.1387,
    'Índice Bolsa EW (pontos)': 0.0697,
    'Renda Fixa - Pós (1 ano)': 0.0642,
    'Renda Fixa - Pré (5 anos)': 0.0024,
    'Renda Fixa - IPCA (2 anos)': 0.0446,
    'Renda Fixa - IPCA (10 anos)': 0.0407,
    'Fundo Imobiliário': 0.0440,
    'Índice Bolsa Estrangeira': 0.0679,
    'FIDC': 0.0658,
    'Valor da Margem de Garantia - Futuro Comprado': 0.1052 # Atenção: 4x a variação esperada do câmbio!
}

vetor_retornos = np.array([retornos_esperados_rodada[c] for c in colunas_ativos])

# 3. OTIMIZAÇÃO DO ÍNDICE DE SHARPE
def sharpe_negativo(pesos):
    retorno_carteira = np.dot(pesos, vetor_retornos)
    volatilidade_carteira = np.sqrt(np.dot(pesos.T, np.dot(cov_anual, pesos)))
    return -(retorno_carteira - taxa_sem_risco) / volatilidade_carteira

limites_por_ativo = [
    (-0.10, 0.50),  # 1. FORT 
    (-0.10, 0.50),  # 2. LMAG
    (-0.10, 0.50),  # 3. VOLT
    (-0.10, 0.50),  # 4. AUTO
    (-0.10, 0.50),  # 5. CAMP
    (-0.10, 0.50),  # 6. PETN
    (-0.10, 0.50),  # 7. MMIN
    (-0.10, 0.50),  # 8. Índice Bolsa EW 
    (-0.10, 1.00),  # 9. Renda Fixa - Pós (1 ano) 
    (-0.10, 0.70),  # 10. Renda Fixa - Pré (5 anos)
    (-0.10, 0.70),  # 11. Renda Fixa - IPCA (2 anos)
    (-0.10, 0.70),  # 12. Renda Fixa - IPCA (10 anos)
    ( 0.00, 0.60),  # 13. Fundo Imobiliário
    (-0.10, 0.50),  # 14. Índice Bolsa Estrangeira
    ( 0.00, 0.60),  # 15. FIDC
    (-0.10, 0.10)   # 16. Contrato Futuro Dólar (permite vendido -10% ou comprado +10%)
    ]

def regra_soma_100(pesos):
    return np.sum(pesos) - 1.0

minhas_regras = {'type': 'eq', 'fun': regra_soma_100}
chute_inicial = [1/16] * 16

resultado = minimize(
    fun= sharpe_negativo,
    x0=chute_inicial,
    method='SLSQP',  
    bounds=limites_por_ativo,
    constraints=minhas_regras
)

# --- BLOCO 5: MOSTRAR OS PESOS FINAIS ---
pesos_finais = resultado.x
ret_otimo = np.dot(pesos_finais, vetor_retornos)
vol_otima = np.sqrt(np.dot(pesos_finais.T, np.dot(cov_anual, pesos_finais)))
for nome_ativo, peso in zip(colunas_ativos, pesos_finais):
    print(f"{nome_ativo:45s}: {peso * 100:6.2f}%")

print(f"\nSharpe Esperado: {-resultado.fun:.4f}")
print(f"Retorno Esperado Anual : {ret_otimo*100:.2f}%")
print(f"Volatilidade Esperada  : {vol_otima*100:.2f}%")


