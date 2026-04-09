# 🩸 Predição e Prescrição de Dosagem de Warfarina com Machine Learning

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![Optuna](https://img.shields.io/badge/Optuna-3.0+-purple.svg)](https://optuna.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Em%20Desenvolvimento-yellow.svg)]()

Desenvolvido por **[Equipe]**  
Coordenado pelo professor **[Coordenador]**  
**[Laboratório] — [Universidade]**

</div>

---

## 📋 Índice

- [Sobre o Projeto](#-sobre-o-projeto)
- [Problema Clínico](#-problema-clínico)
- [Solução Proposta](#-solução-proposta)
- [Arquitetura do Sistema](#-arquitetura-do-sistema)
- [Funcionalidades](#-funcionalidades)
- [Tecnologias Utilizadas](#-tecnologias-utilizadas)
- [Instalação](#-instalação)
- [Guia de Uso](#-guia-de-uso)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Metodologia](#-metodologia)
- [Resultados](#-resultados)
- [Roadmap](#-roadmap)
- [Equipe](#-equipe)
- [Contribuindo](#-contribuindo)
- [Licença](#-licença)
- [Citação](#-citação)

---

## 🎯 Sobre o Projeto

O **Sistema de Predição e Prescrição de Dosagem de Warfarina** é uma plataforma baseada em Machine Learning desenvolvida para auxiliar profissionais de saúde na **recomendação personalizada da dose semanal de warfarina** em pacientes anticoagulados.

O projeto abrange desde o processamento e unificação de dados clínicos reais — provenientes de múltiplos hospitais e formatos — até o treinamento, otimização e diagnóstico de modelos preditivos para a **dose prescrita**, com foco em generalização, rastreabilidade e uso clínico seguro.

### 🏥 Contexto Clínico

A **warfarina** é um anticoagulante oral amplamente utilizado para prevenir eventos tromboembólicos em pacientes com:

- Fibrilação atrial
- Trombose venosa profunda
- Embolia pulmonar
- Válvulas cardíacas mecânicas
- Outras condições de risco trombótico elevado

O monitoramento é realizado através do **INR (International Normalized Ratio)**, que deve permanecer dentro de uma faixa terapêutica específica (geralmente 2,0–3,5, dependendo da indicação) para garantir eficácia anticoagulante sem risco de sangramento excessivo. A dose de warfarina é o principal instrumento de ajuste desse equilíbrio.

### ⚠️ Desafios Atuais

- Alta **variabilidade individual** na resposta à warfarina (genética, dieta, interações medicamentosas)
- **Janela terapêutica estreita**: pequenas variações de dose geram risco de hemorragia ou trombose
- Ajustes predominantemente **empíricos** baseados em protocolos genéricos
- Ausência de **ferramentas preditivas personalizadas** integradas ao fluxo clínico
- Necessidade de **monitoramento frequente** com exames laboratoriais (custo e desconforto ao paciente)

---

## 💡 Problema Clínico

### Desafios na Dosagem de Warfarina

| Problema | Impacto | Frequência Estimada |
|---|---|---|
| Dose inadequada → INR fora da faixa | Risco de sangramento ou trombose | 30–50% dos pacientes |
| Ajuste empírico sem suporte preditivo | Tempo prolongado de estabilização | Muito comum |
| Variabilidade farmacocinética individual | Monitoramento intensivo necessário | Alta |
| Interações medicamentosas e alimentares | Flutuações imprevisíveis no INR | Frequente |

### Dados Epidemiológicos Relevantes

- Aproximadamente **1–2% da população** faz uso de anticoagulantes orais
- Pacientes em tratamento convencional passam **30–40% do tempo** fora da faixa terapêutica ideal
- Risco de sangramento maior: **1–3% ao ano** em pacientes anticoagulados
- O custo econômico e humano do monitoramento intensivo é elevado, especialmente em contextos de baixa renda

---

## 🚀 Solução Proposta

### Objetivo Principal

Desenvolver um **sistema inteligente de predição da dose prescrita de warfarina** que:

1. **Prediz a dose semanal adequada** com base em:
   - Histórico de INR e doses anteriores do paciente
   - Features temporais derivadas (lags, médias móveis, mês)
   - Características demográficas quando disponíveis (idade, sexo)
   - Padrões individuais de resposta

2. **Suporta o raciocínio clínico** com:
   - Métricas de desempenho por modelo e por dataset
   - Diagnóstico automático de overfitting, data drift e data leakage
   - Visualizações comparativas para embasar a escolha do modelo

3. **Mantém rastreabilidade** com:
   - Versionamento automático de modelos treinados
   - Registro de hiperparâmetros, métricas e metadata por experimento
   - Reprodutibilidade garantida por seed fixo

### Benefícios Esperados

- ✅ Redução do tempo fora da faixa terapêutica
- ✅ Diminuição de eventos adversos relacionados à subdose ou superdose
- ✅ Personalização do tratamento com base em histórico individual
- ✅ Redução de custos com consultas e exames de monitoramento
- ✅ Suporte à decisão clínica com base em evidências quantitativas

---

## 🏗️ Arquitetura do Sistema

```mermaid
graph TB
    A[📊 Dados Clínicos Brutos\nPlanilhas Excel — HM e HNE] --> B[🔧 DataManipulation\nEstruturação, tipos, ordenação]
    B --> C1[📋 data_original\nDados brutos estruturados]
    B --> C2[📋 data_original_final\nFeatures temporais adicionadas]
    B --> C3[📅 data_weekly\nInterpolação semanal]
    B --> C4[📅 data_weekly_final\nInterpolação + features temporais]

    C1 & C2 & C3 & C4 --> D[🔄 data_unification.ipynb\nUnificação multi-paciente\nSplit train/test estratificado por dose]

    D --> E[📂 Datasets Unificados\noriginal / original_final\noriginal_merged / original_merged_final]

    E --> F[🤖 ModelTrainer\nds_prediction.ipynb]

    F --> G1[XGBoost]
    F --> G2[LightGBM]
    F --> G3[Random Forest]
    F --> G4[ElasticNet]

    G1 & G2 & G3 & G4 --> H[🎯 Otimização Optuna\nTPE + TimeSeriesSplit CV\nMedianPruner por fold]

    H --> I[🔍 Diagnóstico\nOverfitting, Data Drift\nData Leakage, Feature Importance]

    I --> J[📊 Comparação de Modelos\nMAE / RMSE / R² / MAPE\nGap treino-teste / KS Test]

    J --> K[💾 Modelo Salvo\n.pkl + params.json\nmetadata.json + diagnostics.json]

    K --> L[💊 Predição da Dose Prescrita\nDose semanal recomendada em mg]

    style A fill:#e1f5ff
    style E fill:#fff3cd
    style K fill:#d4edda
    style L fill:#f8d7da
```

---

## ✨ Funcionalidades

### 1. Manipulação e Estruturação de Dados — `DataManipulation`

Classe central de pré-processamento que recebe dados brutos de pacientes individuais e produz quatro versões padronizadas do dataset:

- **Renomeação e tipagem automática** de colunas para schema unificado
- **Ordenação temporal** e reset de índice por paciente
- **Cálculo de `days_since_last_record`** — intervalo entre consultas consecutivas
- **Interpolação semanal** (`data_weekly`): geração de registros semanais regulares com interpolação linear de INR e propagação de dose
- **Feature engineering temporal** (`_final`): lags de INR e dose (1–4 semanas), médias móveis, mês do ano
- **Marcação de registros gerados** (`generated=0/1`) para distinção entre dados reais e interpolados
- **Visualização da série temporal** com faixa terapêutica alvo, pontos reais e interpolados

### 2. Unificação Multi-paciente — `data_unification.ipynb`

Pipeline de processamento em lote que orquestra a `DataManipulation` para toda a base de pacientes:

- Processamento individual e paralelo por paciente com tratamento de erros
- Concatenação e ordenação global dos quatro datasets (original, original_final, weekly, weekly_final)
- Análise de dados faltantes por paciente e remoção de pacientes com `dose_semanal` ausente acima do limiar configurável
- Split temporal train/test estratificado por faixa de dose (tercis) para evitar viés de distribuição
- Salvamento dos datasets prontos para treinamento em Excel

### 3. Incremento de Features — `data_incremention.ipynb`

Pipeline complementar que enriquece os datasets com features demográficas:

- Extração de **data de nascimento** de planilhas do HM e HNE (múltiplos formatos)
- Padronização e deduplicação de nomes de pacientes (remoção de acentos, espaços, extensões de arquivo)
- Merge com datasets existentes priorizando dados do HM com fallback para HNE
- **Cálculo de idade** em anos completos na data de cada exame
- Adição manual de **sexo** como feature categórica
- Geração dos datasets `original_merged` e `original_merged_final`

### 4. Treinamento com Machine Learning — `ModelTrainer`

Classe que encapsula o ciclo completo de treinamento, otimização e diagnóstico:

**Modelos suportados:**
- 🌳 **XGBoost** — gradient boosting robusto com regularização L1/L2
- 💡 **LightGBM** — gradient boosting eficiente com crescimento leaf-wise
- 🌲 **Random Forest** — ensemble de árvores com OOB no modelo final
- 📏 **ElasticNet** — regressão linear com regularização L1+L2 via pipeline de escalonamento

**Otimização de hiperparâmetros:**
- Algoritmo TPE (Tree-structured Parzen Estimator) via Optuna
- Validação cruzada temporal (`TimeSeriesSplit`) com pruning por fold (MedianPruner)
- Penalização configurável da variância dos scores entre folds
- 80–150 trials por modelo com timeout configurável

**Diagnóstico automático:**
- MAE, RMSE, R², MAPE no treino e no teste
- Gap de overfitting com interpretação automática (aceitável / atenção / crítico)
- KS Test para detecção de data drift entre treino e teste
- Verificação de data leakage por correlação de features com o alvo
- Análise de feature importance

### 5. Comparação de Modelos

- Tabela comparativa completa com todas as métricas por modelo
- Visualizações: MAE/RMSE/R² treino vs teste, heatmap de métricas normalizadas, gap de overfitting, ranking por MAE com medalhas
- Tempo de treinamento por modelo

### 6. Salvamento e Versionamento — `save_model`

- `model.pkl` — modelo treinado serializado (joblib)
- `params.json` — hiperparâmetros otimizados
- `metadata.json` — métricas, informações do experimento e timestamp
- `diagnostics.json` — resultados completos de diagnóstico
- `README.txt` — documentação de uso do modelo salvo

---

## 🛠️ Tecnologias Utilizadas

### Core

| Tecnologia | Versão | Uso |
|---|---|---|
| **Python** | 3.8+ | Linguagem base |
| **pandas** | 1.5+ | Manipulação e transformação de dados |
| **NumPy** | 1.24+ | Computação numérica |
| **scikit-learn** | 1.3+ | Preprocessamento, CV e pipelines |

### Machine Learning

| Tecnologia | Versão | Uso |
|---|---|---|
| **XGBoost** | 2.0+ | Gradient Boosting otimizado |
| **LightGBM** | 4.0+ | Gradient Boosting eficiente |
| **Optuna** | 3.0+ | Otimização bayesiana de hiperparâmetros |

### Visualização e Análise

| Tecnologia | Versão | Uso |
|---|---|---|
| **Matplotlib** | 3.7+ | Gráficos base |
| **Seaborn** | 0.12+ | Visualizações estatísticas |
| **SciPy** | 1.10+ | Testes estatísticos (KS Test) |

### I/O e Serialização

| Tecnologia | Versão | Uso |
|---|---|---|
| **openpyxl** | 3.1+ | Leitura e escrita de Excel |
| **joblib** | 1.3+ | Serialização de modelos |

---

## 📥 Instalação

### Pré-requisitos

- Python 3.8 ou superior
- pip (gerenciador de pacotes Python)
- Git (opcional)

### Passo 1: Clonar o Repositório

```bash
git clone https://github.com/[usuario]/warfarina-dose-prediction.git
cd warfarina-dose-prediction
```

### Passo 2: Criar Ambiente Virtual (Recomendado)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Passo 3: Instalar Dependências

```bash
pip install -r requirements.txt
```

### Passo 4: Verificar Instalação

```bash
python -c "import xgboost, lightgbm, optuna; print('✅ Instalação bem-sucedida!')"
```

---

## 📖 Guia de Uso

### 1. Processar dados de um paciente individual

```python
from models.data_manipulator import DataManipulation
import pandas as pd

# Carregar dados brutos do paciente
df_raw = pd.read_excel("data/original.xlsx", sheet_name="full")
df_paciente = df_raw[df_raw['PACIENTE_ARQUIVO'] == 'NOME_PACIENTE']

# Instanciar e processar
dm = DataManipulation(data=df_paciente)

# Obter as quatro versões do dataset
data_original, data_original_final = dm.get_data_original()
data_weekly, data_weekly_final     = dm.get_data_weekly()

# Visualizar série temporal
dm.plot_inr()
```

### 2. Unificar dados de múltiplos pacientes

```python
# Executar o notebook data_unification.ipynb
# Ele processa todos os pacientes, aplica filtros de qualidade e
# salva os datasets prontos em data/ e data/split_data_training/
```

### 3. Treinar modelos

```python
from models.training_model import ModelTrainer
import pandas as pd

df_train = pd.read_excel("data/split_data_training/original/train.xlsx")
df_test  = pd.read_excel("data/split_data_training/original/test.xlsx")

TARGET_COL = "dose_prescrita"
DATE_COL   = "test_data"
NAME_COL   = "paciente"

features = [c for c in df_train.columns
            if c not in [TARGET_COL, DATE_COL, NAME_COL, "fonte_dados"]]

X_train, y_train = df_train[features], df_train[TARGET_COL]
X_test,  y_test  = df_test[features],  df_test[TARGET_COL]

trainer = ModelTrainer(X_train=X_train, y_train=y_train,
                       random_state=42, n_splits=5, verbose=True)
```

### 4. Otimizar e diagnosticar cada modelo

```python
# Treinar e otimizar com Optuna
params_xgb, model_xgb, study_xgb = trainer.train_xgboost(
    n_trials=150, timeout=3600, plot_results=True,
    output_dir_plots="dose_prescrita_results/original/optimization/"
)

# Diagnosticar no conjunto de teste
diagnostics_xgb = trainer.diagnose_model(
    model=model_xgb, X_test=X_test, y_test=y_test,
    model_name="XGBoost",
    output_dir="dose_prescrita_results/original/diagnostics/"
)

# Repetir para LightGBM, RandomForest e ElasticNet
```

### 5. Comparar todos os modelos

```python
trainer.compare_all_models(
    output_dir="dose_prescrita_results/original/comparison",
    name="original"
)
```

### 6. Salvar o melhor modelo

```python
trainer.save_model(
    model_name="XGBoost",
    output_dir="dose_prescrita_results/original/trained_models/xgboost",
    include_diagnostics=True,
    compress=True
)
```

### 7. Carregar modelo salvo para predição

```python
model, metadata = ModelTrainer.load_model_complete(
    base_name="XGBoost_YYYYMMDD_HHMMSS",
    model_dir="dose_prescrita_results/original/trained_models/xgboost"
)

dose_predita = model.predict(X_test.iloc[-1:])[0]
print(f"💊 Dose prescrita prevista: {dose_predita:.1f} mg/semana")
```

---

## 📁 Estrutura do Projeto

```
warfarina-dose-prediction/
│
├── 📂 data/
│   ├── original.xlsx                  # Dataset base estruturado (todos os pacientes)
│   ├── original_final.xlsx            # Dataset base com features temporais
│   ├── original_merged.xlsx           # Dataset com features demográficas (idade, sexo)
│   ├── original_merged_final.xlsx     # Dataset com demográficas + features temporais
│   ├── weekly.xlsx                    # Dataset com interpolação semanal
│   ├── weekly_final.xlsx              # Interpolação semanal + features temporais
│   │
│   └── 📂 split_data_training/        # Splits train/test prontos para treinamento
│       ├── original/
│       │   ├── train.xlsx
│       │   └── test.xlsx
│       ├── original_final/
│       │   ├── train.xlsx
│       │   └── test.xlsx
│       ├── original_merged/
│       │   ├── train.xlsx
│       │   └── test.xlsx
│       └── original_merged_final/
│           ├── train.xlsx
│           └── test.xlsx
│
├── 📂 dose_prescrita_results/         # Resultados dos experimentos de treinamento
│   ├── original/
│   │   ├── comparison/                # Plots e tabelas de comparação entre modelos
│   │   ├── diagnostics/               # Gráficos e JSON de diagnóstico por modelo
│   │   ├── optimization/              # Histórico e plots da otimização Optuna
│   │   └── trained_models/            # Modelos serializados (.pkl) + metadata
│   ├── original_final/
│   │   └── [mesma estrutura acima]
│   ├── original_merged/
│   │   └── [mesma estrutura acima]
│   └── original_merged_final/
│       └── [mesma estrutura acima]
│
├── 📂 models/                         # Código-fonte principal
│   ├── data_manipulator.py            # Classe DataManipulation
│   └── training_model.py              # Classe ModelTrainer
│
├── 📂 versao_inr/                     # Versão anterior do projeto (predição de INR)
│   ├── inr_results/
│   └── inr_prediction.ipynb
│
├── 📄 data_incremention.ipynb         # Pipeline de enriquecimento demográfico
├── 📄 data_unification.ipynb          # Pipeline de unificação multi-paciente
├── 📄 ds_prediction.ipynb             # Notebook principal de treinamento e avaliação
├── 📄 requirements.txt
└── 📄 README.md
```

---

## 🔬 Metodologia

### 1. Coleta e Estruturação de Dados

Os dados clínicos são provenientes de dois hospitais (HM e HNE) em formatos distintos, contendo:

| Campo | Descrição |
|---|---|
| `paciente` | Identificador do paciente |
| `test_data` | Data do exame de INR |
| `inr` | Valor de INR medido |
| `dose_semanal` | Dose semanal de warfarina em mg |
| `dose_prescrita` | **Alvo do modelo** — dose prescrita pelo médico em mg |
| `inr_min` / `inr_max` | Faixa terapêutica alvo individual |
| `inr_medio_alvo` | INR alvo médio |
| `fonte_dados` | Hospital de origem |

A classe `DataManipulation` padroniza nomenclaturas, ordena temporalmente, aplica tipagem adequada e calcula `days_since_last_record` antes de qualquer derivação.

### 2. Feature Engineering

```
Features derivadas de INR:
├── inr_lag_1, inr_lag_2, inr_lag_3, inr_lag_4     (lags de 1 a 4 semanas)
├── inr_roll_window_2, inr_roll_window_4             (médias móveis com shift=1)

Features derivadas de dose semanal:
├── dose_semanal_lag_1, dose_semanal_lag_2           (lags de dose)
├── dose_semanal_roll_window_2                       (média móvel com shift=1)

Features temporais:
├── month                                            (mês do exame)
├── days_since_last_record                           (intervalo entre consultas)

Features demográficas (datasets _merged):
├── idade                                            (calculada na data do exame)
└── sexo                                             (variável categórica)
```

Todas as médias móveis utilizam `shift(1)` para evitar data leakage. As primeiras linhas sem lags completos são removidas após o feature engineering.

### 3. Interpolação Semanal

Para os datasets `weekly`, registros com frequência irregular são padronizados para intervalos semanais de 7 dias (tolerância de ±3 dias). Registros reais são priorizados; semanas sem exame recebem interpolação linear do INR e propagação da dose mais recente. A coluna `generated` distingue dados reais (0) de interpolados (1).

### 4. Split Train/Test

O split é feito de forma **estratificada por faixa de dose** (tercis da distribuição de `dose_semanal`) para garantir representatividade das diferentes faixas de dosagem em ambos os conjuntos. O conjunto de teste tem no mínimo 1.500–2.000 registros. A divisão é temporal dentro de cada paciente (80% treino, 20% teste).

### 5. Modelagem e Otimização

**Validação cruzada temporal:**
```
TimeSeriesSplit com n_splits=5
Fold 1: Train[t0..t_n1] → Val[t_n1..t_n2]
Fold 2: Train[t0..t_n2] → Val[t_n2..t_n3]
...
Fold 5: Train[t0..t_n4] → Val[t_n4..t_n5]
```

**Otimização por Optuna:**
- Algoritmo: TPE (Tree-structured Parzen Estimator)
- Trials: 80–150 por modelo
- Função objetivo: `MAE + penalty_weight × std(MAE_folds)` — penaliza modelos instáveis
- Pruning: MedianPruner ativado por fold a partir do fold 2
- Seed fixo por reprodutibilidade

### 6. Diagnóstico

| Verificação | Critério |
|---|---|
| Overfitting | Gap MAE (treino vs teste) com interpretação automática |
| Data Drift | KS Test p-value > 0,05 (distribuições semelhantes) |
| Data Leakage | Correlação de features com alvo < 0,95 |
| Estabilidade CV | Desvio padrão dos folds reportado |

---

## 📊 Resultados

### Experimentos Realizados

Quatro variantes de dataset foram utilizadas nos experimentos, cada uma com quatro modelos (XGBoost, LightGBM, Random Forest, ElasticNet):

| Dataset | Features Adicionais | Objetivo |
|---|---|---|
| `original` | Apenas dados clínicos base | Baseline |
| `original_final` | + Features temporais (lags, médias móveis, mês) | Efeito do feature engineering |
| `original_merged` | + Idade e sexo | Efeito das features demográficas |
| `original_merged_final` | + Demográficas + features temporais | Melhor combinação |

### Performance dos Modelos

> Os resultados abaixo serão preenchidos com os valores obtidos ao final dos experimentos.

#### Dataset: `original`

| Modelo | MAE (CV) | MAE (Teste) | RMSE (Teste) | R² (Teste) | MAPE (Teste) | Gap MAE |
|---|---|---|---|---|---|---|
| **XGBoost** | — | — | — | — | — | — |
| **LightGBM** | — | — | — | — | — | — |
| **Random Forest** | — | — | — | — | — | — |
| **ElasticNet** | — | — | — | — | — | — |

#### Dataset: `original_final`

| Modelo | MAE (CV) | MAE (Teste) | RMSE (Teste) | R² (Teste) | MAPE (Teste) | Gap MAE |
|---|---|---|---|---|---|---|
| **XGBoost** | — | — | — | — | — | — |
| **LightGBM** | — | — | — | — | — | — |
| **Random Forest** | — | — | — | — | — | — |
| **ElasticNet** | — | — | — | — | — | — |

#### Dataset: `original_merged`

| Modelo | MAE (CV) | MAE (Teste) | RMSE (Teste) | R² (Teste) | MAPE (Teste) | Gap MAE |
|---|---|---|---|---|---|---|
| **XGBoost** | — | — | — | — | — | — |
| **LightGBM** | — | — | — | — | — | — |
| **Random Forest** | — | — | — | — | — | — |
| **ElasticNet** | — | — | — | — | — | — |

#### Dataset: `original_merged_final`

| Modelo | MAE (CV) | MAE (Teste) | RMSE (Teste) | R² (Teste) | MAPE (Teste) | Gap MAE |
|---|---|---|---|---|---|---|
| **XGBoost** | — | — | — | — | — | — |
| **LightGBM** | — | — | — | — | — | — |
| **Random Forest** | — | — | — | — | — | — |
| **ElasticNet** | — | — | — | — | — | — |

### Diagnóstico Geral

> A ser preenchido com os resultados dos diagnósticos (overfitting, drift, leakage) por dataset e modelo.

---

## 🗺️ Roadmap

### ✅ Fase 1: Estrutura Base (Concluída)

- [x] Pipeline de processamento individual (`DataManipulation`)
- [x] Interpolação semanal de dados faltantes
- [x] Feature engineering temporal (lags, médias móveis, mês)
- [x] Pipeline de unificação multi-paciente (`data_unification.ipynb`)
- [x] Split train/test estratificado por faixa de dose
- [x] Classe `ModelTrainer` com 4 modelos ML
- [x] Otimização automática com Optuna (TPE + TimeSeriesSplit + MedianPruner)
- [x] Diagnóstico automático (overfitting, drift, leakage, feature importance)
- [x] Comparação automática de modelos
- [x] Salvamento e versionamento de modelos

### 🔄 Fase 2: Enriquecimento e Avaliação (Em Andamento)

- [x] Extração de dados demográficos (idade, sexo) de múltiplas fontes
- [x] Geração dos datasets `original_merged` e `original_merged_final`
- [ ] Avaliação comparativa completa dos 4 datasets × 4 modelos (16 experimentos)
- [ ] Análise do impacto do feature engineering e das features demográficas
- [ ] Análise de feature importance consolidada entre experimentos

### 📅 Fase 3: Produto Clínico (Planejada)

- [ ] Sistema de recomendação de dosagem baseado na dose predita
- [ ] API REST para predições em tempo real
- [ ] Interface web para uso clínico (dashboard)
- [ ] Integração com sistemas hospitalares (HIS/LIS)
- [ ] Monitoramento de drift e degradação do modelo em produção
- [ ] Re-treinamento automático com novos dados

### 🚀 Fase 4: Expansão (Planejada)

- [ ] Modelos de deep learning (LSTM / Transformer) para séries temporais
- [ ] Incorporação de dados de farmacogenética
- [ ] Suporte a múltiplos anticoagulantes (rivaroxabana, apixabana)
- [ ] App mobile para acompanhamento do paciente

---

## 👥 Equipe

### [Nome do Laboratório] — [Nome da Universidade]

**Coordenação**
- Prof. Dr. [Nome] — Coordenador do projeto
- Prof. Dr. [Nome] — Co-orientador (opcional)

**Equipe de Desenvolvimento**
- [Nome] — [Papel]
- [Nome] — [Papel]
- [Nome] — [Papel]

**Consultoria Clínica**
- Dr. [Nome] — [Especialidade]

### Instituições Parceiras

- 🏥 [Hospital 1]
- 🏥 [Hospital 2]

---

## 🤝 Contribuindo

Contribuições são muito bem-vindas! Este é um projeto de pesquisa acadêmica aberto.

### Como Contribuir

1. **Fork** o repositório
2. Crie uma **branch** para sua feature (`git checkout -b feature/MinhaFeature`)
3. **Commit** suas mudanças (`git commit -m 'Add: MinhaFeature'`)
4. **Push** para a branch (`git push origin feature/MinhaFeature`)
5. Abra um **Pull Request**

### Áreas de Contribuição

- 🐛 Reportar bugs e inconsistências
- 💡 Sugerir novas features clínicas ou técnicas
- 📝 Melhorar documentação
- 🧪 Adicionar testes unitários
- 📊 Propor novas visualizações ou métricas
- 🏥 Validação clínica dos resultados

### Diretrizes

- Siga o [PEP 8](https://pep8.org/) para código Python
- Documente funções com docstrings no padrão Google/NumPy
- Mantenha commits atômicos e descritivos
- Adicione testes para novas funcionalidades quando aplicável

---

## 📄 Licença

Este projeto está licenciado sob a **MIT License** — veja o arquivo [LICENSE](LICENSE) para detalhes.

```
Copyright (c) 2024 [Laboratório] — [Universidade]
```

---

## 📚 Citação

Se você utilizar este projeto em sua pesquisa, por favor cite:

```bibtex
@software{warfarina_dose_prediction_2024,
  author      = {[Autores]},
  title       = {Sistema de Predição e Prescrição de Dosagem de Warfarina com Machine Learning},
  year        = {2024},
  publisher   = {GitHub},
  url         = {https://github.com/[usuario]/warfarina-dose-prediction},
  institution = {[Universidade]},
  laboratory  = {[Laboratório]}
}
```

---

## ⚠️ Disclaimer

**IMPORTANTE**: Este sistema é uma **ferramenta de apoio à decisão clínica** e **NÃO substitui** o julgamento de médicos e farmacêuticos. As predições geradas devem sempre ser:

1. ✅ Avaliadas por profissional de saúde qualificado
2. ✅ Consideradas no contexto clínico completo e individual do paciente
3. ✅ Ajustadas conforme fatores não capturados pelo modelo (comorbidades, medicações, dieta)
4. ✅ Acompanhadas de monitoramento laboratorial contínuo (INR)

O uso deste sistema é de **responsabilidade exclusiva** dos profissionais de saúde que o utilizam.

---

<div align="center">

**Desenvolvido com ❤️ por [Laboratório] — [Universidade]**

[⬆ Voltar ao topo](#-predição-e-prescrição-de-dosagem-de-warfarina-com-machine-learning)

</div>
