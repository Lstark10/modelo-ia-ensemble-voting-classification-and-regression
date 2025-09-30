# Ensemble Voting - Classificação e Regressão

Este projeto demonstra a implementação de técnicas de ensemble learning usando **Voting Classifier** e **Voting Regressor** do scikit-learn. O projeto inclui dois estudos de caso completos: um problema de classificação para conversão de leads e um problema de regressão para predição de custos médicos.

## 📋 Índice

- [Visão Geral](#visão-geral)
- [Datasets](#datasets)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Tecnologias Utilizadas](#tecnologias-utilizadas)
- [Instalação](#instalação)
- [Como Executar](#como-executar)
- [Metodologia](#metodologia)
- [Modelos Implementados](#modelos-implementados)
- [Resultados](#resultados)
- [Contribuições](#contribuições)

## 🎯 Visão Geral

O **Ensemble Voting** é uma técnica de machine learning que combina as predições de múltiplos algoritmos diferentes para criar um modelo mais robusto e preciso. Este projeto explora duas variantes:

- **Voting Classifier** (Hard/Soft Voting): Para problemas de classificação
- **Voting Regressor**: Para problemas de regressão

### Vantagens do Voting Ensemble:

- ✅ Reduz overfitting
- ✅ Melhora a generalização
- ✅ Combina pontos fortes de diferentes algoritmos
- ✅ Aumenta a robustez das predições

## 📊 Datasets

### 1. Dataset de Leads (Classificação)

**Arquivo:** `leads_cleaned.csv`

- **Objetivo:** Prever se um lead será convertido em cliente (Converted: 0 ou 1)
- **Características:** 9.075 registros com 17 features
- **Features principais:**
  - Lead Origin, Lead Source
  - Do Not Email, Do Not Call
  - Total Visits, Total Time Spent on Website
  - Page Views Per Visit, Last Activity
  - Canais de aquisição (Search, Newspaper, Digital Advertisement, etc.)

### 2. Dataset de Custos Médicos (Regressão)

**Arquivo:** `healthcosts_cleaned.csv`

- **Objetivo:** Prever custos médicos individuais (medical charges)
- **Características:** 1.339 registros com 7 features
- **Features principais:**
  - age: Idade do beneficiário
  - sex: Sexo (male/female)
  - bmi: Índice de massa corporal
  - children: Número de filhos
  - smoker: Se é fumante (0/1)
  - region: Região geográfica

## 🗂️ Estrutura do Projeto

```
ensemble_voting_classification_and_regression/
├── README.md                           # Documentação do projeto
├── requirements.txt                    # Dependências do projeto
├── voting_classification.ipynb         # Notebook de classificação
├── voting_regression.ipynb            # Notebook de regressão
├── leads_cleaned.csv                  # Dataset de leads (pré-processado)
├── healthcosts_cleaned.csv            # Dataset de custos médicos (pré-processado)
├── preprocessor_dataset_leads.pkl     # Preprocessador para dados de leads
└── preprocessor_dataset_healthcosts.pkl # Preprocessador para dados de saúde
```

## 🛠️ Tecnologias Utilizadas

### Bibliotecas Principais:

- **pandas** - Manipulação e análise de dados
- **numpy** - Computação numérica
- **scikit-learn** - Algoritmos de machine learning
- **plotly** - Visualizações interativas
- **scipy** - Computação científica
- **joblib** - Serialização de objetos Python

### Algoritmos de Machine Learning:

- **Logistic Regression** - Classificação linear
- **SVM (Support Vector Machine)** - Classificação com kernel linear
- **Decision Tree** - Árvore de decisão
- **Linear Regression** - Regressão linear
- **ElasticNet** - Regressão com regularização L1 e L2

## 🚀 Instalação

OBS: Caso queira optar por executar em ambientes como Google collab ou Anaconda jupyter, basta descomentar a primeira célula do arquivo ipynb e executar o arquivo caso esteja faltando alguma dependencia. É uma alternativa ao arquivo requirements.txt.

1. **Clone o repositório:**

```bash
git clone <url-do-repositorio>
cd ensemble_voting_classification_and_regression
```

2. **Crie um ambiente virtual (recomendado):**

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# ou
source venv/bin/activate  # Linux/Mac
```

3. **Instale as dependências:**

```bash
pip install -r requirements.txt
```

## 🏃‍♂️ Como Executar

### Opção 1: Jupyter Notebook

```bash
jupyter notebook
```

Abra os arquivos `voting_classification.ipynb` ou `voting_regression.ipynb`

### Opção 2: VS Code

Abra o projeto no VS Code e execute as células dos notebooks diretamente no editor.

### Sequência de Execução:

1. Execute primeiro o notebook de classificação (`voting_classification.ipynb`)
2. Em seguida, execute o notebook de regressão (`voting_regression.ipynb`)
3. Ambos utilizam preprocessadores já salvos (arquivos .pkl)

## 🔬 Metodologia

### Preprocessing

- **Dados categóricos:** Encoding adequado para variáveis categóricas
- **Normalização:** Aplicação de técnicas de scaling quando necessário
- **Divisão dos dados:** 80% treino / 20% teste (random_state=51)

### Classificação (Voting Classifier)

1. **Modelos base:**

   - Logistic Regression
   - SVM com kernel linear
   - Decision Tree Classifier

2. **Estratégia de voting:**
   - **Hard Voting:** Votação pela maioria das predições
   - **Soft Voting:** Votação pela média das probabilidades

### Regressão (Voting Regressor)

1. **Modelos base:**

   - Linear Regression
   - ElasticNet (α=1.0, l1_ratio=0.5)
   - Decision Tree Regressor

2. **Combinação:** Média das predições dos modelos base

## 📈 Modelos Implementados

### VotingClassifier

```python
voting_classifier = VotingClassifier(
    estimators=[
        ('logistic regression', LogisticRegression()),
        ('svc', SVC(kernel='linear')),
        ('decision tree', DecisionTreeClassifier())
    ],
    voting='hard'  # ou 'soft'
)
```

### VotingRegressor

```python
voting_regressor = VotingRegressor(
    estimators=[
        ('linear regression', LinearRegression()),
        ('elastic', ElasticNet(alpha=1.0, l1_ratio=0.5)),
        ('decision tree', DecisionTreeRegressor())
    ]
)
```

## 📊 Resultados

### Métricas de Avaliação

#### Classificação:

- **Accuracy Score** - Precisão geral do modelo
- **Precision Score** - Precisão para a classe positiva
- **Recall Score** - Sensibilidade do modelo
- **F1 Score** - Harmônica entre precisão e recall
- **Confusion Matrix** - Matriz de confusão
- **Visualizações** - Gráficos interativos com Plotly

#### Regressão:

- **RMSE (Root Mean Square Error)** - Erro quadrático médio
- **R² Score** - Coeficiente de determinação
- **Visualizações** - Scatter plots de valores reais vs preditos

### Vantagens Observadas:

- Melhor generalização comparado aos modelos individuais
- Maior robustez nas predições
- Redução da variância dos resultados

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
