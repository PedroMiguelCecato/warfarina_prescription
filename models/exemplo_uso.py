"""
exemplo_uso.py
==============
Demonstração completa do fluxo:

    ModelTrainer  →  TrainingResult
    ModelEvaluator ← TrainingResult  →  DiagnosticResult
    ModelRegistry  ← TrainingResult + DiagnosticResult

As três classes são independentes entre si; o "contrato" é feito por
dois dataclasses que circulam entre elas:
    - TrainingResult   : saída do ModelTrainer
    - DiagnosticResult : saída do ModelEvaluator

Estrutura visual:
    ┌─────────────────┐
    │  ModelTrainer   │  train_xgboost() → TrainingResult
    └────────┬────────┘
             │ TrainingResult
    ┌────────▼────────┐
    │  ModelEvaluator │  diagnose(result, X_test, y_test) → DiagnosticResult
    └────────┬────────┘
             │ TrainingResult + DiagnosticResult
    ┌────────▼────────┐
    │  ModelRegistry  │  save(result, diagnostic) → arquivos em disco
    └─────────────────┘
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split

from model_trainer import ModelTrainer
from model_evaluator import ModelEvaluator
from model_registry import ModelRegistry


# ===========================================================================
# EXEMPLO 1 — REGRESSÃO (fluxo completo passo a passo)
# ===========================================================================

def exemplo_regressao():
    print("\n" + "="*70)
    print("  EXEMPLO 1 — REGRESSÃO")
    print("="*70)

    # --- Dados sintéticos ---
    X, y = make_regression(n_samples=2000, n_features=20, noise=0.1, random_state=42)
    X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(20)])
    y = pd.Series(y, name="target")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # -----------------------------------------------------------------------
    # PASSO 1: Treinar modelos
    # -----------------------------------------------------------------------
    trainer = ModelTrainer(
        X_train=X_train,
        y_train=y_train,
        task="regression",
        random_state=42,
        n_splits=5,
    )

    # Treinar individualmente
    result_xgb  = trainer.train_xgboost(n_trials=30)
    result_lgb  = trainer.train_lightgbm(n_trials=30)
    result_en   = trainer.train_elasticnet(n_trials=20)

    # Ou treinar tudo de uma vez:
    # all_results = trainer.train_all(n_trials_dict={"xgboost": 30, "lightgbm": 30})

    print(result_xgb.summary())

    # -----------------------------------------------------------------------
    # PASSO 2: Avaliar / diagnosticar
    # -----------------------------------------------------------------------
    evaluator = ModelEvaluator(
        X_train=X_train,
        y_train=y_train,
        task="regression",
    )

    # Diagnóstico individual
    diag_xgb = evaluator.diagnose(result_xgb, X_test, y_test)
    diag_lgb = evaluator.diagnose(result_lgb, X_test, y_test)
    diag_en  = evaluator.diagnose(result_en,  X_test, y_test)

    # Comparação automática (usa diagnósticos já calculados)
    ranking_df = evaluator.compare(
        results=[result_xgb, result_lgb, result_en],
        X_test=X_test,
        y_test=y_test,
    )

    # Plotar histórico de otimização de um modelo específico
    evaluator.plot_optimization(result_xgb)

    # -----------------------------------------------------------------------
    # PASSO 3: Salvar modelos
    # -----------------------------------------------------------------------
    registry = ModelRegistry(output_dir="saved_models_regressao")

    # Salvar um modelo com diagnóstico
    saved_files = registry.save(result_xgb, diagnostic=diag_xgb, X_train_columns=X_train.columns)
    print(f"\nArquivos salvos:")
    for key, path in saved_files.items():
        print(f"  {key}: {path.name}")

    # Salvar todos de uma vez
    all_diagnostics = evaluator.get_all_diagnostics()   # {"XGBoost": diag_xgb, ...}
    all_results = {"xgboost": result_xgb, "lightgbm": result_lgb, "elasticnet": result_en}
    registry.save_all(all_results, diagnostics=all_diagnostics)

    # -----------------------------------------------------------------------
    # PASSO 4: Carregar modelo
    # -----------------------------------------------------------------------

    # Listar modelos disponíveis
    df_models = registry.list_models()

    # Carregar a versão mais recente do XGBoost
    model_loaded, meta = registry.load_latest("XGBoost")
    preds = model_loaded.predict(X_test)
    print(f"\nModelo carregado: {meta['model_name']}")
    print(f"MAE (CV salvo)  : {meta['cv_metric']:.4f}")
    print(f"Primeiras 5 predições: {preds[:5].round(3)}")

    # Acessar diagnóstico salvo no metadata
    if "diagnostics" in meta:
        diag_salvo = meta["diagnostics"]
        print(f"MAE test (salvo): {diag_salvo['mae_test']:.4f}")

    return result_xgb, diag_xgb


# ===========================================================================
# EXEMPLO 2 — CLASSIFICAÇÃO
# ===========================================================================

def exemplo_classificacao():
    print("\n" + "="*70)
    print("  EXEMPLO 2 — CLASSIFICAÇÃO")
    print("="*70)

    X, y = make_classification(n_samples=2000, n_features=15, n_informative=10,
                                random_state=42)
    X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(15)])
    y = pd.Series(y, name="label")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Treino ---
    trainer = ModelTrainer(X_train, y_train, task="classification", n_splits=5)

    result_xgb  = trainer.train_xgboost(n_trials=20)
    result_lr   = trainer.train_logistic_regression(n_trials=20)

    # --- Avaliação ---
    evaluator = ModelEvaluator(X_train, y_train, task="classification")
    diag_xgb = evaluator.diagnose(result_xgb, X_test, y_test)
    diag_lr  = evaluator.diagnose(result_lr,  X_test, y_test)

    ranking = evaluator.compare(
        results=[result_xgb, result_lr],
        X_test=X_test,
        y_test=y_test,
    )

    # --- Persistência ---
    registry = ModelRegistry(output_dir="saved_models_classificacao")
    registry.save(result_lr, diagnostic=diag_lr, X_train_columns=X_train.columns)

    model, meta = registry.load_latest("LogisticRegression")
    preds = model.predict(X_test)   # Pipeline normaliza internamente — dados BRUTOS
    print(f"\nLogisticRegression carregada, accuracy: {(preds == y_test).mean():.4f}")


# ===========================================================================
# EXEMPLO 3 — COMO PASSAR RESULTADO ENTRE CLASSES DIRETAMENTE
# (forma mais compacta para scripts de produção)
# ===========================================================================

def fluxo_compacto(X_train, y_train, X_test, y_test, task="regression"):
    """
    Fluxo mínimo: treina → avalia → salva → carrega.
    Mostra com clareza o que cada classe produz e consome.
    """

    # ---- TREINO -----------------------------------------------------------
    #   Entrada : X_train, y_train
    #   Saída   : TrainingResult (model, best_params, study, cv_metric, ...)
    trainer  = ModelTrainer(X_train, y_train, task=task)
    result   = trainer.train_xgboost(n_trials=30)          # → TrainingResult

    # ---- AVALIAÇÃO --------------------------------------------------------
    #   Entrada : TrainingResult  (do ModelTrainer)
    #   Saída   : DiagnosticResult (mae_test, r2_test, ks_pvalue, ...)
    evaluator = ModelEvaluator(X_train, y_train, task=task)
    diagnostic = evaluator.diagnose(result, X_test, y_test)  # → DiagnosticResult

    # ---- PERSISTÊNCIA -----------------------------------------------------
    #   Entrada : TrainingResult + DiagnosticResult
    #   Saída   : arquivos em disco; carregamento por load() ou load_latest()
    registry = ModelRegistry(output_dir="saved_models")
    registry.save(
        result,
        diagnostic=diagnostic,          # pode ser None se quiser só salvar o modelo
        X_train_columns=X_train.columns,
    )

    # ---- CARGA (outro script / outro momento) ----------------------------
    model, meta = registry.load_latest("XGBoost")
    preds = model.predict(X_test)

    return preds, meta


# ===========================================================================
# Ponto de entrada
# ===========================================================================

if __name__ == "__main__":
    # Regressão completa
    result_reg, diag_reg = exemplo_regressao()

    # Classificação
    exemplo_classificacao()

    # Fluxo compacto de exemplo
    X, y = make_regression(n_samples=500, n_features=10, random_state=0)
    X  = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    y  = pd.Series(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2)
    fluxo_compacto(Xtr, ytr, Xte, yte)
