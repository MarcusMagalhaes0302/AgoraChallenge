# Otimização de Carteira: Challenge Ágora

Modelo quantitativo que desenvolvi como responsável pela parte quantitativa da minha equipe, em nível universitário. O objetivo é encontrar uma alocação de ativos com alto Índice de Sharpe, levando em conta a incerteza das estimativas de retorno.

## Sobre o Challenge Ágora Academy

Competição universitária do Grupo Bradesco (Ágora Academy e Bradesco Asset Management) que simula uma gestora de investimentos. Equipes de quatro alunos administram um capital fictício em seis rodadas, cada uma representando um ano, e são avaliadas pelo Índice de Sharpe.

## Como o modelo funciona

A versão mais recente (Ano 6) segue estas etapas:

1. **Dados:** lê de uma planilha os retornos esperados, a matriz de covariância e a taxa livre de risco de 15 ativos.
2. **Ajuste da covariância:** aplica um encolhimento (*shrinkage*) de 5% em direção à diagonal.
3. **Simulações:** gera 500 cenários com ruído nos retornos, proporcional à incerteza de cada ativo.
4. **Otimização:** em cada cenário, minimiza o Sharpe negativo com `scipy.optimize.minimize` (método SLSQP), sem venda a descoberto, com limite por ativo e pesos somando 100%.
5. **Consolidação:** calcula a média dos pesos, zera posições abaixo de 1% e arredonda o resultado.
6. **Testes de estresse:** avalia a carteira com retornos desfavoráveis e com volatilidade 15% maior.

## Tecnologias

Python, Jupyter, NumPy, pandas, SciPy e joblib.

## Estrutura do repositório

```
├── README.md
├── requirements.txt
└── notebooks/        (uma pasta para cada etapa do projeto)
```

## Como executar

1. Instale as dependências: `pip install -r requirements.txt`
2. Coloque a planilha de dados na mesma pasta do notebook.
3. Abra o notebook com `jupyter notebook` e execute as células.

Os dados do simulador não são publicados, conforme o regulamento do Challenge.