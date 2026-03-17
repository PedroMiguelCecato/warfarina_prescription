"""
model_trainer.py
================
Responsabilidade ÚNICA: treinar modelos com otimização de hiperparâmetros via Optuna.

Modelos suportados:
    - XGBoost
    - LightGBM
    - Random Forest
    - ElasticNet  (retorna Pipeline com StandardScaler embutido)
    - Logistic Regression (retorna Pipeline com StandardScaler embutido)

Retorno padrão de cada método train_*:
    TrainingResult (dataclass) contendo:
        - model_name : str
        - model      : modelo treinado (ou Pipeline)
        - best_params: dict
        - study      : optuna.Study
        - cv_mae     : float  (np.nan para modelos de classificação)
        - cv_metric  : float  (métrica principal do CV)
        - metric_name: str    ("MAE", "Accuracy", etc.)
"""

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Dataclass de resultado — contrato entre ModelTrainer e ModelEvaluator
# ---------------------------------------------------------------------------

@dataclass
class TrainingResult:
    """
    Objeto de transferência entre ModelTrainer → ModelEvaluator → ModelRegistry.

    Attributes
    ----------
    model_name  : Nome legível do modelo (ex: "XGBoost")
    model       : Modelo treinado. Pode ser um Pipeline (ElasticNet, LogisticRegression)
                  ou um estimador direto (XGBoost, LightGBM, RandomForest).
    best_params : Hiperparâmetros ótimos encontrados pelo Optuna.
    study       : Estudo Optuna completo (para análises posteriores).
    cv_metric   : Valor da métrica de CV (positivo; ex: MAE=1.23 ou Accuracy=0.87).
    metric_name : Nome da métrica de CV ("MAE", "Accuracy", etc.).
    training_time_seconds : Tempo de treinamento em segundos.
    n_trials_requested    : Trials solicitados.
    n_trials_completed    : Trials efetivamente concluídos.
    n_trials_pruned       : Trials podados.
    """
    model_name: str
    model: Any
    best_params: Dict
    study: optuna.Study
    cv_metric: float
    metric_name: str
    training_time_seconds: float = 0.0
    n_trials_requested: int = 0
    n_trials_completed: int = 0
    n_trials_pruned: int = 0

    # cv_mae mantido por compatibilidade; espelha cv_metric para regressão
    @property
    def cv_mae(self) -> float:
        return self.cv_metric if self.metric_name == "MAE" else float("nan")

    def summary(self) -> str:
        lines = [
            f"{'='*60}",
            f"  Modelo  : {self.model_name}",
            f"  {self.metric_name} (CV) : {self.cv_metric:.6f}",
            f"  Trials  : {self.n_trials_completed} completos / "
            f"{self.n_trials_pruned} podados",
            f"  Tempo   : {self.training_time_seconds/60:.2f} min",
            f"{'='*60}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ModelTrainer
# ---------------------------------------------------------------------------

class ModelTrainer:
    """
    Treinador automatizado de modelos com otimização Optuna.

    Parameters
    ----------
    X_train      : pd.DataFrame  — features de treinamento (sem NaN/Inf)
    y_train      : pd.Series     — target de treinamento
    task         : "regression" | "classification"
    random_state : int           — seed para reprodutibilidade
    n_splits     : int           — folds do TimeSeriesSplit
    verbose      : bool          — exibe logs

    Exemplo
    -------
    >>> trainer = ModelTrainer(X_train, y_train, task="regression")
    >>> result = trainer.train_xgboost(n_trials=100)
    >>> print(result.summary())
    """

    _SUPPORTED_TASKS = ("regression", "classification")

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        task: str = "regression",
        random_state: int = 42,
        n_splits: int = 5,
        verbose: bool = True,
    ):
        if task not in self._SUPPORTED_TASKS:
            raise ValueError(f"task deve ser um de {self._SUPPORTED_TASKS}")

        self.X_train = X_train.copy()
        self.y_train = y_train.copy()
        self.task = task
        self.random_state = random_state
        self.n_splits = n_splits
        self.verbose = verbose

        self.tscv = TimeSeriesSplit(n_splits=n_splits)
        self._validate_data()

        if self.verbose:
            self._print_init_banner()

    # ------------------------------------------------------------------
    # Validação
    # ------------------------------------------------------------------

    def _validate_data(self):
        if not isinstance(self.X_train, pd.DataFrame):
            raise TypeError("X_train deve ser um pandas DataFrame")
        if len(self.X_train) != len(self.y_train):
            raise ValueError("X_train e y_train devem ter o mesmo número de amostras")

        n_nans = self.X_train.isnull().sum().sum()
        if n_nans > 0:
            cols = self.X_train.columns[self.X_train.isnull().any()].tolist()
            raise ValueError(f"X_train contém {n_nans} NaNs nas colunas: {cols}")

        numeric = self.X_train.select_dtypes(include=[np.number]).columns
        if len(numeric) and np.isinf(self.X_train[numeric].values).any():
            raise ValueError("X_train contém valores infinitos")

        y = pd.Series(self.y_train)
        if y.isnull().any():
            raise ValueError("y_train contém valores nulos")

        zero_var = self.X_train.columns[self.X_train.std() == 0].tolist()
        if zero_var:
            warnings.warn(f"Features com variância zero (considere remover): {zero_var}")

    def _print_init_banner(self):
        print("=" * 60)
        print("  ModelTrainer inicializado")
        print("=" * 60)
        print(f"  Tarefa       : {self.task}")
        print(f"  X_train      : {self.X_train.shape}")
        print(f"  CV folds     : {self.n_splits}")
        print(f"  Random state : {self.random_state}")
        print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    def _create_study(self, name: str, n_startup: int = 20) -> optuna.Study:
        sampler = TPESampler(
            seed=self.random_state,
            n_startup_trials=n_startup,
            multivariate=True,
        )
        pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)
        return optuna.create_study(
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            study_name=name,
        )

    def _cv_score(
        self,
        estimator,
        scoring: str = "neg_mean_absolute_error",
    ) -> Tuple[float, float]:
        """Retorna (mean, std) do cross_val_score."""
        scores = cross_val_score(
            estimator,
            self.X_train,
            self.y_train,
            cv=self.tscv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        return float(np.mean(scores)), float(np.std(scores))

    def _build_result(
        self,
        model_name: str,
        model: Any,
        best_params: Dict,
        study: optuna.Study,
        start_time: float,
        n_trials: int,
        metric_name: str,
    ) -> TrainingResult:
        elapsed = time.time() - start_time
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]

        # cv_metric sempre positivo
        raw = study.best_value
        # Para regressão usamos neg_MAE (raw negativo) → inversão
        # Para classificação usamos accuracy (raw positivo) → mantém
        cv_metric = -raw if metric_name == "MAE" else raw

        if self.verbose:
            print(f"\n✅ {model_name} — {metric_name} (CV): {cv_metric:.6f}")
            print(f"   Trials: {len(completed)} completos / {len(pruned)} podados")
            print(f"   Tempo : {elapsed/60:.2f} min\n")

        return TrainingResult(
            model_name=model_name,
            model=model,
            best_params=best_params,
            study=study,
            cv_metric=cv_metric,
            metric_name=metric_name,
            training_time_seconds=elapsed,
            n_trials_requested=n_trials,
            n_trials_completed=len(completed),
            n_trials_pruned=len(pruned),
        )

    # ------------------------------------------------------------------
    # XGBoost
    # ------------------------------------------------------------------

    def train_xgboost(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = 3600,
    ) -> TrainingResult:
        """Treina XGBoost com otimização Optuna (regressão ou classificação)."""

        if self.verbose:
            print(f"🚀 Treinando XGBoost — {n_trials} trials")

        is_clf = self.task == "classification"
        scoring = "accuracy" if is_clf else "neg_mean_absolute_error"
        metric_name = "Accuracy" if is_clf else "MAE"
        direction_sign = 1 if is_clf else -1  # accuracy já é positivo; MAE precisamos inverter

        def objective(trial):
            params = {
                "objective": "binary:logistic" if is_clf else "reg:squarederror",
                "eval_metric": "logloss" if is_clf else "mae",
                "random_state": self.random_state,
                "tree_method": "hist",
                "n_jobs": -1,
                "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.6, 1.0),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "max_delta_step": trial.suggest_int("max_delta_step", 0, 5),
            }
            estimator = xgb.XGBClassifier(**params) if is_clf else xgb.XGBRegressor(**params)
            mean, std = self._cv_score(estimator, scoring)
            penalty = 0.1 * std
            return mean - penalty  # maximize

        study = self._create_study("xgboost_opt")
        start = time.time()
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=1,
                       show_progress_bar=self.verbose)

        best = study.best_trial.params.copy()
        best.update({
            "objective": "binary:logistic" if is_clf else "reg:squarederror",
            "eval_metric": "logloss" if is_clf else "mae",
            "random_state": self.random_state,
            "tree_method": "hist",
            "n_jobs": -1,
        })

        cls = xgb.XGBClassifier if is_clf else xgb.XGBRegressor
        model = cls(**best)
        model.fit(self.X_train, self.y_train)

        return self._build_result("XGBoost", model, best, study, start, n_trials, metric_name)

    # ------------------------------------------------------------------
    # LightGBM
    # ------------------------------------------------------------------

    def train_lightgbm(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = 3600,
    ) -> TrainingResult:
        """Treina LightGBM com otimização Optuna."""

        if self.verbose:
            print(f"💡 Treinando LightGBM — {n_trials} trials")

        is_clf = self.task == "classification"
        scoring = "accuracy" if is_clf else "neg_mean_absolute_error"
        metric_name = "Accuracy" if is_clf else "MAE"

        def objective(trial):
            params = {
                "objective": "binary" if is_clf else "regression",
                "metric": "binary_logloss" if is_clf else "mae",
                "verbosity": -1,
                "random_state": self.random_state,
                "n_jobs": -1,
                "force_col_wise": True,
                "boosting_type": "gbdt",
                "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
            }
            cls = lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor
            mean, std = self._cv_score(cls(**params), scoring)
            return mean - 0.05 * std

        study = self._create_study("lightgbm_opt")
        start = time.time()
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=1,
                       show_progress_bar=self.verbose)

        best = study.best_trial.params.copy()
        best.update({
            "objective": "binary" if is_clf else "regression",
            "metric": "binary_logloss" if is_clf else "mae",
            "verbosity": -1,
            "random_state": self.random_state,
            "n_jobs": -1,
            "force_col_wise": True,
            "boosting_type": "gbdt",
        })

        cls = lgb.LGBMClassifier if is_clf else lgb.LGBMRegressor
        model = cls(**best)
        model.fit(self.X_train, self.y_train)

        return self._build_result("LightGBM", model, best, study, start, n_trials, metric_name)

    # ------------------------------------------------------------------
    # Random Forest
    # ------------------------------------------------------------------

    def train_randomforest(
        self,
        n_trials: int = 80,
        timeout: Optional[int] = 3600,
    ) -> TrainingResult:
        """Treina Random Forest com otimização Optuna."""

        if self.verbose:
            print(f"🌲 Treinando RandomForest — {n_trials} trials")

        is_clf = self.task == "classification"
        scoring = "accuracy" if is_clf else "neg_mean_absolute_error"
        metric_name = "Accuracy" if is_clf else "MAE"

        def objective(trial):
            params = {
                "random_state": self.random_state,
                "n_jobs": -1,
                "bootstrap": True,
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [6, 10, 15, 20, None]),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7]),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_samples": trial.suggest_categorical("max_samples", [0.6, 0.7, 0.8, 0.9, None]),
                "criterion": trial.suggest_categorical(
                    "criterion",
                    ["gini", "entropy"] if is_clf else ["squared_error", "absolute_error", "friedman_mse"],
                ),
                "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.01),
                "max_leaf_nodes": trial.suggest_categorical("max_leaf_nodes", [None, 50, 100, 200, 500]),
                "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.01),
            }
            cls = RandomForestClassifier if is_clf else RandomForestRegressor
            mean, std = self._cv_score(cls(**params), scoring)
            return mean - 0.05 * std

        study = self._create_study("randomforest_opt")
        start = time.time()
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=1,
                       show_progress_bar=self.verbose)

        best = study.best_trial.params.copy()
        best.update({"random_state": self.random_state, "n_jobs": -1, "bootstrap": True})

        cls = RandomForestClassifier if is_clf else RandomForestRegressor
        model = cls(**best)
        model.fit(self.X_train, self.y_train)

        return self._build_result("RandomForest", model, best, study, start, n_trials, metric_name)

    # ------------------------------------------------------------------
    # ElasticNet  (regressão; Pipeline com scaler embutido)
    # ------------------------------------------------------------------

    def train_elasticnet(
        self,
        n_trials: int = 80,
        timeout: Optional[int] = 3600,
    ) -> TrainingResult:
        """
        Treina ElasticNet com otimização Optuna.
        O modelo retornado é um Pipeline(StandardScaler + ElasticNet).
        Use dados BRUTOS para predição — o Pipeline escala internamente.
        """
        if self.task != "regression":
            raise ValueError("ElasticNet só suporta task='regression'.")

        if self.verbose:
            print(f"📏 Treinando ElasticNet — {n_trials} trials")

        def objective(trial):
            params = {
                "alpha": trial.suggest_float("alpha", 1e-5, 10.0, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
                "max_iter": 10000,
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "selection": trial.suggest_categorical("selection", ["cyclic", "random"]),
                "random_state": self.random_state,
            }
            pipe = Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(**params))])
            mean, std = self._cv_score(pipe)
            return mean - 0.05 * std

        study = self._create_study("elasticnet_opt")
        start = time.time()
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=-1,
                       show_progress_bar=self.verbose)

        best = study.best_trial.params.copy()
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", ElasticNet(**best, max_iter=10000, random_state=self.random_state)),
        ])
        pipe.fit(self.X_train, self.y_train)

        return self._build_result("ElasticNet", pipe, best, study, start, n_trials, "MAE")

    # ------------------------------------------------------------------
    # Logistic Regression  (classificação; Pipeline com scaler embutido)
    # ------------------------------------------------------------------

    def train_logistic_regression(
        self,
        n_trials: int = 60,
        timeout: Optional[int] = 1800,
    ) -> TrainingResult:
        """
        Treina Logistic Regression com otimização Optuna.
        O modelo retornado é um Pipeline(StandardScaler + LogisticRegression).
        Use dados BRUTOS para predição — o Pipeline escala internamente.
        """
        if self.task != "classification":
            raise ValueError("LogisticRegression só suporta task='classification'.")

        if self.verbose:
            print(f"📊 Treinando LogisticRegression — {n_trials} trials")

        def objective(trial):
            solver = trial.suggest_categorical("solver", ["lbfgs", "saga"])
            penalty = trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet", None])

            # Compatibilidade solver × penalty
            if penalty == "l1" and solver == "lbfgs":
                penalty = "l2"
            if penalty == "elasticnet" and solver != "saga":
                solver = "saga"

            l1_ratio = None
            if penalty == "elasticnet":
                l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)

            params = {
                "C": trial.suggest_float("C", 1e-4, 100.0, log=True),
                "penalty": penalty,
                "solver": solver,
                "max_iter": 5000,
                "random_state": self.random_state,
                "l1_ratio": l1_ratio,
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(**params)),
            ])
            mean, std = self._cv_score(pipe, scoring="accuracy")
            return mean - 0.05 * std

        study = self._create_study("logistic_opt")
        start = time.time()
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=-1,
                       show_progress_bar=self.verbose)

        best = study.best_trial.params.copy()
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**best, max_iter=5000, random_state=self.random_state)),
        ])
        pipe.fit(self.X_train, self.y_train)

        return self._build_result("LogisticRegression", pipe, best, study, start, n_trials, "Accuracy")

    # ------------------------------------------------------------------
    # Treinar tudo de uma vez
    # ------------------------------------------------------------------

    def train_all(
        self,
        n_trials_dict: Optional[Dict[str, int]] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, TrainingResult]:
        """
        Treina todos os modelos compatíveis com a task definida.

        Parameters
        ----------
        n_trials_dict : ex. {"xgboost": 100, "lightgbm": 80, "randomforest": 60}
        timeout       : timeout por modelo em segundos

        Returns
        -------
        dict[model_name, TrainingResult]
        """
        defaults_regression = {"xgboost": 100, "lightgbm": 100, "randomforest": 80, "elasticnet": 60}
        defaults_classification = {"xgboost": 100, "lightgbm": 100, "randomforest": 80, "logistic_regression": 60}

        defaults = defaults_regression if self.task == "regression" else defaults_classification
        cfg = n_trials_dict or defaults

        method_map = {
            "xgboost": self.train_xgboost,
            "lightgbm": self.train_lightgbm,
            "randomforest": self.train_randomforest,
            "elasticnet": self.train_elasticnet,
            "logistic_regression": self.train_logistic_regression,
        }

        results: Dict[str, TrainingResult] = {}
        for key, n_trials in cfg.items():
            if key not in method_map:
                print(f"⚠️ Modelo desconhecido: {key} — ignorado.")
                continue
            try:
                results[key] = method_map[key](n_trials=n_trials, timeout=timeout)
            except Exception as exc:
                print(f"❌ Erro ao treinar {key}: {exc}")

        return results
