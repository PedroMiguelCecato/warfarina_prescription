# Predição retrospectiva da dose semanal de warfarina

O projeto compara quatro modelos de regressão e uma referência baseada na dose atual. A avaliação usa um conjunto de teste congelado e o alvo é a dose semanal registrada, em mg. O dashboard permite explorar os resultados da rodada e simular casos fictícios. As simulações são experimentais e destinam-se à análise retrospectiva em pesquisa.

## Arquitetura

```text
EDA e split congelado por paciente
    ↓
Treinamento independente por algoritmo e base
    ├── ElasticNet
    ├── RandomForest
    ├── LightGBM
    └── XGBoost
    ↓
Auditoria dos oito pacotes e avaliação final congelada
    ↓
Dashboard interativo e simulação experimental
```

| Notebook | Etapa |
| --- | --- |
| [eda_base_inicial.ipynb](eda_base_inicial.ipynb) | Analisa a base de origem, prepara Clean e Incremented e define o split e os folds por paciente. |
| [treinamento_elasticnet.ipynb](treinamento_elasticnet.ipynb), [treinamento_randomforest.ipynb](treinamento_randomforest.ipynb), [treinamento_lightgbm.ipynb](treinamento_lightgbm.ipynb) e [treinamento_xgboost.ipynb](treinamento_xgboost.ipynb) | Documentam a seleção de hiperparâmetros e o ajuste independente de cada algoritmo nas duas bases. |
| [avaliacao_final.ipynb](avaliacao_final.ipynb) | Confere o protocolo, o inventário e a integridade dos pacotes. A rodada congelada compara os oito ajustes e a referência nas coortes completas e no recorte pareado. |
| [dashboard_interativo.ipynb](dashboard_interativo.ipynb) | Lê a publicação local congelada. Exibe comparações, diagnósticos, estratos e interpretação dos modelos. A simulação usa os ajustes congelados a partir de entradas fictícias. |

## Ambiente

A rodada foi validada com Python 3.14.5. Execute os comandos a partir da raiz do repositório.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

**Linux e macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

## Dados e artefatos locais

Os arquivos privados ficam fora do Git. Para executar uma etapa que depende deles, disponibilize localmente os arquivos autorizados nos caminhos relativos esperados, com o conteúdo da rodada correspondente.

- A EDA lê `data/df_base.xlsx`. O treinamento e a avaliação usam a configuração do split, o manifesto de pacientes e os arquivos de treino e teste em `data/split_data_training/`, nas subpastas `df_base_clean/` e `df_base_incremented/`.
- Os ajustes oficiais ficam em `models/<algoritmo>/<base>/oficial/`, com `model.pkl`, `params.json` e `metadata.json`. Os CSVs de treino e de CV ficam locais. Os dois binários RandomForest oficiais também ficam locais porque armazenam predições out-of-bag por registro de treino. As figuras agregadas ficam em `plots/training/<algoritmo>/<base>/oficial/`.
- O [protocolo congelado](docs/protocolo_avaliacao_final.json), o [manifesto de auditoria](results/auditoria_final/manifesto_artefatos.json) e o [manifesto da publicação](results/avaliacao_final/manifest.json) registram as regras e os hashes da rodada. Para consultar a avaliação concluída, preserve os CSVs locais congelados em `results/avaliacao_final/`.

## Abrir o dashboard

Abra `dashboard_interativo.ipynb` no JupyterLab, selecione o kernel da `.venv` e execute **Restart Kernel → Run All**. O dashboard usa os CSVs locais da publicação. O painel de contexto de treinamento usa os artefatos de CV e Optuna já produzidos. A simulação de cada base precisa dos respectivos quatro ajustes oficiais e dos arquivos exigidos pela validação de integridade.

A avaliação publicada e o dashboard usam resultados retrospectivos. Execute as simulações com entradas fictícias e limpe os outputs de sessões locais antes de compartilhar os notebooks.

## Testes

Com o ambiente virtual ativo, instale `pytest==9.2.0` para executar a suíte de validação. Os testes da avaliação usam dados sintéticos. Parte dos testes do dashboard lê os arquivos privados congelados nos caminhos acima.

```bash
python -m pytest tests/test_avaliacao_dashboard.py tests/test_dashboard_interativo.py -q
```
