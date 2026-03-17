"""
exemplo_model_trainer.py
========================
Demonstração completa do ModelTrainer unificado.

TrainingResult agora é uma inner class do ModelTrainer — sem import separado.
A task é definida UMA VEZ no __init__; cada train_* se adapta automaticamente.
"""

import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from model_trainer import ModelTrainer


# ===========================================================================
# Dados sintéticos
# ===========================================================================

# Regressão
X_reg, y_reg = make_regression(n_samples=1000, n_features=15, noise=0.1, random_state=42)
X_reg = pd.DataFrame(X_reg, columns=[f"feat_{i}" for i in range(15)])
y_reg = pd.Series(y_reg, name="target")
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2)

# Classificação
X_clf, y_clf = make_classification(n_samples=1000, n_features=15, n_informative=8, random_state=42)
X_clf = pd.DataFrame(X_clf, columns=[f"feat_{i}" for i in range(15)])
y_clf = pd.Series(y_clf, name="label")
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clf, y_clf, test_size=0.2)


# ===========================================================================
# 1. Acesso por atributo (forma principal recomendada)
# ===========================================================================

print("\n" + "=" * 60)
print("  1. ACESSO POR ATRIBUTO — REGRESSÃO")
print("=" * 60)

trainer_reg = ModelTrainer(X_train_r, y_train_r, task="regression")
result = trainer_reg.train_xgboost(n_trials=10)

# Campos do TrainingResult
print(result.summary())

model       = result.model        # XGBRegressor treinado
study       = result.study        # optuna.Study (análises extras)
best_params = result.best_params  # hiperparâmetros ótimos
cv_metric   = result.cv_metric    # MAE de CV (positivo)
metric_name = result.metric_name  # "MAE"
cv_mae      = result.cv_mae       # atalho: igual a cv_metric para regressão
is_pipeline = result.is_pipeline  # False para XGBoost
task_inf    = result.task         # "regression" (inferido)
tempo       = result.training_time_seconds
n_compl     = result.n_trials_completed
n_pruned    = result.n_trials_pruned

print(f"model       : {type(model).__name__}")
print(f"cv_metric   : {cv_metric:.4f}  (= cv_mae: {cv_mae:.4f})")
print(f"metric_name : {metric_name}")
print(f"is_pipeline : {is_pipeline}")
print(f"task        : {task_inf}")
print(f"tempo       : {tempo:.1f}s")
print(f"trials      : {n_compl} completos / {n_pruned} podados")

# Usar o modelo direto
preds = model.predict(X_test_r)
print(f"\nPrimeiras predições: {preds[:5].round(2)}")


# ===========================================================================
# 2. Desempacotamento posicional (útil em scripts compactos)
#    Ordem: model_name, model, best_params, study, cv_metric,
#           metric_name, training_time_seconds,
#           n_trials_requested, n_trials_completed, n_trials_pruned
# ===========================================================================

print("\n" + "=" * 60)
print("  2. DESEMPACOTAMENTO — LIGHTGBM REGRESSÃO")
print("=" * 60)

(model_name, model, best_params, study,
 cv_metric, metric_name, tempo, *_) = trainer_reg.train_lightgbm(n_trials=10)

print(f"Desempacotado: {model_name} | MAE={cv_metric:.4f} | {tempo:.1f}s")


# ===========================================================================
# 3. Classificação — o trainer decide o estimador automaticamente
# ===========================================================================

print("\n" + "=" * 60)
print("  3. CLASSIFICAÇÃO AUTOMÁTICA")
print("=" * 60)

trainer_clf = ModelTrainer(X_train_c, y_train_c, task="classification")

result_xgb = trainer_clf.train_xgboost(n_trials=10)
print(result_xgb.summary())
print(f"Tipo do modelo : {type(result_xgb.model).__name__}")   # XGBClassifier
print(f"cv_mae         : {result_xgb.cv_mae}")                 # nan (classificação)
print(f"cv_metric      : {result_xgb.cv_metric:.4f}")          # Accuracy

result_lr = trainer_clf.train_logistic_regression(n_trials=10)
print(result_lr.summary())
print(f"is_pipeline  : {result_lr.is_pipeline}")   # True


# ===========================================================================
# 4. Pipeline (ElasticNet / LogReg) — dados BRUTOS para predição
# ===========================================================================

print("\n" + "=" * 60)
print("  4. ELASTICNET — PIPELINE COM SCALER EMBUTIDO")
print("=" * 60)

result_en = trainer_reg.train_elasticnet(n_trials=10)
print(result_en.summary())
print(f"is_pipeline : {result_en.is_pipeline}")   # True

# Dados BRUTOS — o Pipeline normaliza internamente
preds_en = result_en.model.predict(X_test_r)
print(f"Predições ElasticNet (5 primeiras): {preds_en[:5].round(2)}")


# ===========================================================================
# 5. Erros claros quando task é incompatível
# ===========================================================================

print("\n" + "=" * 60)
print("  5. ERROS DE INCOMPATIBILIDADE DE TASK")
print("=" * 60)

try:
    trainer_clf.train_elasticnet()          # classificação → ElasticNet inválido
except ValueError as e:
    print(f"✅ ValueError capturado: {e}")

try:
    trainer_reg.train_logistic_regression() # regressão → LogReg inválido
except ValueError as e:
    print(f"✅ ValueError capturado: {e}")


# ===========================================================================
# 6. Treinar tudo de uma vez
# ===========================================================================

print("\n" + "=" * 60)
print("  6. TRAIN_ALL — TODOS OS MODELOS DE UMA VEZ")
print("=" * 60)

all_results = trainer_reg.train_all(
    n_trials_dict={"xgboost": 5, "lightgbm": 5, "elasticnet": 5}
)

for key, r in all_results.items():
    print(f"  {key:<25} {r.metric_name} CV = {r.cv_metric:.4f}")

# Acessar modelo individualmente
xgb_model   = all_results["xgboost"].model
xgb_study   = all_results["xgboost"].study
lgb_params  = all_results["lightgbm"].best_params
en_pipeline = all_results["elasticnet"].model  # Pipeline

print(f"\nXGBoost model  : {type(xgb_model).__name__}")
print(f"Optuna trials  : {len(xgb_study.trials)}")
print(f"ElasticNet pipe: {type(en_pipeline).__name__}")


# ===========================================================================
# 7. Passando result para ModelEvaluator / ModelRegistry
#    (mostra que o TrainingResult viaja sozinho — sem import extra)
# ===========================================================================

print("\n" + "=" * 60)
print("  7. PASSANDO TrainingResult PARA OUTRAS CLASSES")
print("=" * 60)

result_para_avaliar = trainer_reg.train_xgboost(n_trials=5)

# ModelEvaluator recebe o result diretamente
# from model_evaluator import ModelEvaluator
# evaluator = ModelEvaluator(X_train_r, y_train_r, task="regression")
# diag = evaluator.diagnose(result_para_avaliar, X_test_r, y_test_r)

# ModelRegistry recebe o result diretamente
# from model_registry import ModelRegistry
# registry = ModelRegistry(output_dir="saved_models")
# registry.save(result_para_avaliar)

print(f"result_para_avaliar.model_name : {result_para_avaliar.model_name}")
print(f"result_para_avaliar.task       : {result_para_avaliar.task}")
print(f"result_para_avaliar.cv_metric  : {result_para_avaliar.cv_metric:.4f}")
print(f"TrainingResult é da classe     : {type(result_para_avaliar).__name__}")
print(f"Definida em                    : {type(result_para_avaliar).__qualname__}")
